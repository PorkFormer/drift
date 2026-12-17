"""Offline only. Reuse drift's frozen panel, BF16 model checks, seeds and verifier."""

import argparse
import json
import os
import runpy
import tempfile
from pathlib import Path

from .site import RLVR, SOURCE, sha


def panel(checkpoint, out, weights=None):
    import yaml

    inputs = {"MATH500": str(RLVR / "data/math500/math-500-verl.parquet")}
    for year in (2024, 2025):
        inputs[f"AIME{year}"] = str(RLVR / f"data/rlvr/aime-{year}-verl.parquet")

    def hf(path):
        return dict(
            step=int(path.name.removeprefix("global_step_")), path=str(path / "actor/huggingface")
        )

    cfg = dict(
        output=str(out), datasets=inputs, checkpoints=dict(P=hf(SOURCE), G=hf(SOURCE), D=hf(checkpoint))
    )
    if weights is not None:
        cfg["checkpoints"]["D"]["path"] = str(weights)
    path = out / "panel.yaml"
    path.write_text(yaml.safe_dump(cfg))
    os.environ["DRIFT_CONFIG"] = str(path)
    runpy.run_module("panel", run_name="__main__")
    rows = json.loads((out / "panel.json").read_text())
    if len(rows) != 188 or any(len(r["seeds"]) != 4 for r in rows):
        raise ValueError("wrong evaluation protocol")


def smoke(folder, out):
    import torch
    from protocol import verifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompt = json.loads((out / "panel.json").read_text())[0]
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.float32, local_files_only=True
    ).eval()
    if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
        raise RuntimeError("loaded weights not tied")
    ids = torch.tensor([prompt["prompt_token_ids"]])
    with torch.inference_mode():
        generated = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=16,
            pad_token_id=tokenizer.eos_token_id,
        )
    tokens = generated[0, ids.shape[1] :].tolist()
    if not tokens:
        raise RuntimeError("empty response")
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    score = verifier()(solution_str=text, ground_truth=prompt["ground_truth"])
    result = dict(
        mode="transformers_cpu_smoke",
        question_id=prompt["question_id"],
        tokens=tokens,
        text=text,
        score=score,
        weights=sha(out / "weights.json"),
        panel=sha(out / "panel.json"),
    )
    (out / "smoke.json").write_text(json.dumps(result, indent=2))
    print("SMOKE_PASS", result)


def main():
    from .weights import prepare

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--force-merge", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    out = Path.cwd()
    folder = prepare(checkpoint, out, args.force_merge)
    panel(checkpoint, out, folder)
    if args.smoke:
        smoke(folder, out)
        return
    from worker import run

    with tempfile.TemporaryDirectory(prefix="weights-", dir=out) as tmp:
        run(
            "checkpoint",
            Path(tmp),
            False,
            tied_output=True,
            select=lambda condition, key: "D",
            sources={"G": folder, "D": folder},
        )
    (out / "evaluation.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(checkpoint),
                hf=str(folder),
                weights=sha(out / "weights.json"),
                panel=sha(out / "panel.json"),
                implementation=sha(out / "source/manifest.sha256"),
            )
        )
    )


if __name__ == "__main__":
    main()
