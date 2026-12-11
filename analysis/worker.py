import hashlib
import json
import re
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from common import HERE, band, cfg, paths, tensors
from modules import component
from protocol import sampling, verifier
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def origin(condition, key):
    if condition.startswith("E"):
        es, bs, ws = condition[1::2]
        val = (
            es
            if key == "model.embed_tokens.weight"
            else ws
            if key == "lm_head.weight"
            else bs
        )
        return "GD"[int(val)]
    base, region = condition.split("-")
    broad, layer, fine = component(key)
    selected = region in (broad, fine) or (
        isinstance(layer, int) and band(layer) == region
    )
    return ("D" if base == "G" else "G") if selected else base


def fingerprint(x):
    return hashlib.sha256(
        x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def build(
    condition, dest, *, sources=paths, select=origin, output=HERE, tied_output=False
):
    for p in sources["G"].iterdir():
        if p.suffix in (".json", ".jinja") and not p.name.endswith(".index.json"):
            shutil.copyfile(p, dest / p.name)
    c = json.loads((dest / "config.json").read_text())
    tied = c["tie_word_embeddings"]
    c["tie_word_embeddings"] = tied_output
    # Old vLLM config inspection also expects a numeric BOS and legacy rope_theta.
    tok = AutoTokenizer.from_pretrained(dest)
    c["bos_token_id"] = c.get("bos_token_id") or tok.eos_token_id
    if "rope_parameters" in c:
        c["rope_theta"] = c["rope_parameters"]["rope_theta"]
    (dest / "config.json").write_text(json.dumps(c))
    manifest = {}
    index = {}
    chunk = {}
    size = 0

    def flush():
        nonlocal size
        if not chunk:
            return
        file = f"weights-{len(index):05d}.safetensors"
        save_file(chunk, str(dest / file), metadata={"format": "pt"})
        index.update({k: file for k in chunk})
        chunk.clear()
        size = 0

    with ExitStack() as stack:
        h = {r: tensors(sources[r], stack) for r in "GD"}
        assert set(h["G"]) == set(h["D"])
        keys = set(h["G"])
        if tied_output:
            assert tied and "lm_head.weight" not in keys
            assert select(condition, "lm_head.weight") == select(
                condition, "model.embed_tokens.weight"
            )
        else:
            keys.add("lm_head.weight")
        for k in sorted(keys):
            src = select(condition, k)
            sk = "model.embed_tokens.weight" if tied and k == "lm_head.weight" else k
            if isinstance(src, float):
                a = torch.lerp(
                    h["G"][sk].get_tensor(sk).float(),
                    h["D"][sk].get_tensor(sk).float(),
                    src,
                )
            else:
                a = h[src][sk].get_tensor(sk)
            a = a.bfloat16().contiguous()
            chunk[k] = a
            manifest[k] = dict(role=src, source_key=sk, bf16_sha256=fingerprint(a))
            size += a.numel() * 2
            if size >= 800_000_000:
                flush()
        flush()
    (dest / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": index})
    )
    for file in set(index.values()):
        with safe_open(str(dest / file), framework="pt") as f:
            for k in f.keys():
                assert fingerprint(f.get_tensor(k)) == manifest[k]["bf16_sha256"]
    (output / "sources").mkdir(exist_ok=True)
    (output / "sources" / f"{condition}.json").write_text(json.dumps(manifest))
    if condition in ("E0B0W0", "E1B1W1"):
        role = select(condition, "lm_head.weight")
        ids = torch.tensor([[1, 2, 3, 4], [20, 42, 64, 7]], device="cuda")
        vals = []
        with torch.inference_mode():
            for path in [sources[role], dest]:
                model = AutoModelForCausalLM.from_pretrained(
                    path,
                    dtype=torch.bfloat16,
                    device_map="cuda",
                    attn_implementation="eager",
                ).eval()
                a = model.get_input_embeddings().weight
                b = model.get_output_embeddings().weight
                assert (a.data_ptr() == b.data_ptr()) == (
                    path == sources[role] and tied
                )
                vals.append(model(ids).logits.cpu())
                del model, a, b
        assert torch.equal(*vals)
        torch.cuda.empty_cache()
        (output / f"equivalence_{role}.json").write_text(
            json.dumps(
                dict(
                    inputs=ids.tolist(),
                    max_abs_diff=0,
                    logits_shape=list(vals[0].shape),
                    untied_reload=True,
                )
            )
        )
    return manifest


def inspect_runtime(model):
    import hashlib

    import torch

    def digest(t, n):
        return hashlib.sha256(
            t[:n].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()

    a = model.model.embed_tokens.weight
    b = model.lm_head.weight
    n = model.config.vocab_size
    return dict(
        separate=a.data_ptr() != b.data_ptr(), embedding=digest(a, n), head=digest(b, n)
    )


def run(
    condition,
    dest,
    smoke,
    *,
    tied_output=False,
    sources=paths,
    select=origin,
    output=HERE,
    panel_file=None,
):
    from vllm import LLM, SamplingParams

    manifest = build(
        condition,
        dest,
        tied_output=tied_output,
        sources=sources,
        select=select,
        output=output,
    )
    tok = AutoTokenizer.from_pretrained(dest)
    panel = json.loads((panel_file or output / "panel.json").read_text())
    records = output / "generations" / condition
    records.mkdir(parents=True, exist_ok=True)
    jobs = [
        (p, s)
        for p in panel
        for s in p["seeds"]
        if not (records / f"{p['question_id']}_{s}.json").exists()
    ]
    llm = LLM(
        model=str(dest),
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=9216,
        gpu_memory_utilization=0.87,
        max_num_seqs=96,
        max_num_batched_tokens=16384,
        enable_prefix_caching=True,
        seed=42,
        generation_config="vllm",
        enforce_eager=True,
    )
    checks = llm.apply_model(inspect_runtime)
    assert len(checks) == 1 and checks[0] == dict(
        separate=not tied_output,
        embedding=manifest["model.embed_tokens.weight"]["bf16_sha256"],
        head=manifest["model.embed_tokens.weight" if tied_output else "lm_head.weight"][
            "bf16_sha256"
        ],
    ), checks
    # A short request exercises decoding before these weights are evaluated.
    test = llm.generate(
        [dict(prompt_token_ids=panel[0]["prompt_token_ids"])],
        SamplingParams(max_tokens=8, temperature=0),
        use_tqdm=False,
    )
    assert test[0].outputs[0].token_ids
    if smoke:
        return
    score = verifier()
    special = {i: tok.convert_ids_to_tokens(i) for i in tok.all_special_ids}
    for i in range(0, len(jobs), 96):
        batch = jobs[i : i + 96]
        out = llm.generate(
            [dict(prompt_token_ids=p["prompt_token_ids"]) for p, s in batch],
            [SamplingParams(**sampling(cfg["horizon"], s)) for p, s in batch],
            use_tqdm=False,
        )
        for (p, s), o in zip(batch, out, strict=True):
            y = o.outputs[0]
            ids = list(y.token_ids)
            assert ids and y.finish_reason in ("stop", "length")
            text = tok.decode(ids, skip_special_tokens=True)
            v = score(solution_str=text, ground_truth=p["ground_truth"])
            file = records / f"{p['question_id']}_{s}.json"
            rec = dict(
                condition=condition,
                dataset=p["dataset"],
                question_id=p["question_id"],
                seed=s,
                token_ids=ids,
                text=text,
                correct=v["acc"],
                pred=v["pred"],
                invalid=v["pred"] in ("[INVALID]", "", None),
                finish=y.finish_reason,
                stop_reason=y.stop_reason,
                length=len(ids),
                cap=len(ids) == cfg["horizon"],
                eos=ids[-1] == tok.eos_token_id,
                terminal_special=special.get(ids[-1]),
                non_eos_special={
                    name: ids.count(j)
                    for j, name in special.items()
                    if j != tok.eos_token_id and j in ids
                },
            )
            tmp = file.with_suffix(".part")
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(file)
        print(condition, "saved", i + len(batch), "of", len(jobs), flush=True)


if __name__ == "__main__":
    condition = sys.argv[1]
    if not re.fullmatch(
        r"E[01]B[01]W[01]|[GD]-(Early|Middle|Late|Attention|MLP|[qkvo]_proj|gate_proj|up_proj|down_proj|Normalization)",
        condition,
    ):
        raise ValueError(f"Unknown intervention: {condition}")
    with TemporaryDirectory(prefix="weights-", dir=HERE) as tmp:
        run(condition, Path(tmp), "--smoke" in sys.argv)
