"""Fixed-advantage local policy gradient and crossed backbone VJPs, no updates."""

import json
import math
import sys
import time
from collections import defaultdict
from itertools import groupby

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from .resources import measure
from .settings import checkpoints as paths
from .settings import output as here

records = json.loads((here / "pilot/fixed.json").read_text())
assert len(records) == 64 and len({r["question"] for r in records}) == 8
den = sum(sum(r["response_mask"]) for r in records)


def load(step):
    m = AutoModelForCausalLM.from_pretrained(
        paths[step], dtype=torch.float32, device_map="cuda", attn_implementation="sdpa"
    )
    m.train()
    assert (
        m.config.attention_dropout == 0
        and m.lm_head.weight is m.model.embed_tokens.weight
    )
    m.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return m


def square(x):
    return sum(
        t.double().square().sum().item() for t in x.detach().reshape(-1).split(1 << 21)
    )


def dot(x, y):
    return sum(
        a.double().dot(b.double()).item()
        for a, b in zip(
            x.detach().reshape(-1).split(1 << 21), y.detach().reshape(-1).split(1 << 21)
        )
    )


def backbone(m, r, norms):
    ids = torch.tensor(r["ids"], device="cuda")[None, :]
    assert r["attention_mask"] == [1] * ids.numel() and r["response_mask"] == [0] * r[
        "prompt_length"
    ] + [1] * (ids.numel() - r["prompt_length"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m.model(ids, use_cache=False, output_hidden_states=True)
    for j, x in enumerate(out.hidden_states):
        if x.requires_grad:
            x.register_hook(lambda g, j=j: norms.__setitem__(str(j), square(g)))
    # HF hidden_states[-1] is post-final norm; separately measure its input.
    return out.last_hidden_state


def signal(m, h, r, head_grad):
    off = r["prompt_length"] - 1
    y = torch.tensor(r["ids"][off + 1 :], device="cuda")
    v = h.detach().requires_grad_()
    weight = m.lm_head.weight.detach().requires_grad_(head_grad)
    for i in range(0, len(y), 64):
        idx = slice(off + i, off + i + 64)
        # Exclude final unpredicted position.
        hs = v[0, idx][: len(y[i : i + 64])]
        loss = F.cross_entropy(
            F.linear(hs.float(), weight), y[i : i + 64], reduction="sum"
        ) * (r["advantage"] / den)
        loss.backward()
    return v.grad.detach(), weight.grad


def capture_final(m, norms):
    def hook(_, args):
        if args[0].requires_grad:
            args[0].register_hook(
                lambda g: norms.__setitem__("pre_final_norm", square(g))
            )

    return m.model.norm.register_forward_pre_hook(hook)


def dump(name, data):
    p = here / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(p)


def validate_split(m):
    # Compare both pathways against native tied autograd on identical prefixes.
    r = next(r.copy() for r in records if r["advantage"] != 0)
    n = min(len(r["ids"]), r["prompt_length"] + 48)
    for k in ("ids", "response_mask", "attention_mask"):
        r[k] = r[k][:n]
    eh = m.model.embed_tokens.weight
    b = m.model.norm.weight
    h = backbone(m, r, {})
    off = r["prompt_length"] - 1
    targets = torch.tensor(r["ids"][off + 1 :], device="cuda")
    loss = F.cross_entropy(
        F.linear(h[0, off:-1].float(), eh), targets, reduction="sum"
    ) * (r["advantage"] / den)
    native = torch.autograd.grad(loss, (eh, b))
    h = backbone(m, r, {})
    upstream, head = signal(m, h, r, True)
    inp, bb = torch.autograd.grad(h, (eh, b), grad_outputs=upstream)
    errors = [
        math.sqrt(square(x - y) / max(square(x), 1e-30))
        for x, y in zip(native, (inp + head, bb))
    ]
    assert max(errors) < 2e-4, errors
    return dict(
        question=r["question"],
        seed=r["seed"],
        response_tokens=n - r["prompt_length"],
        relative_error_EH=errors[0],
        relative_error_final_norm=errors[1],
    )


def natural(step):
    start = time.monotonic()
    m = load(step)
    check = validate_split(m)
    groups = []
    streams = []
    total = {}
    d = defaultdict(float)
    for question, group in groupby(records, key=lambda r: r["question"]):
        m.zero_grad(set_to_none=True)
        head = None
        for r in group:
            norms = {}
            handle = capture_final(m, norms)
            try:
                h = backbone(m, r, norms)
                grad, last = signal(m, h, r, True)
                h.backward(grad)
            finally:
                handle.remove()
            if head is None:
                head = last
            else:
                head.add_(last)
            del h, grad, last
            streams.append(dict(question=question, seed=r["seed"], hidden_energy=norms))
        inp = m.model.embed_tokens.weight.grad
        item = dict(
            question=question,
            input=square(inp),
            head=square(head),
            input_head_dot=dot(inp, head),
        )
        item["EH"] = square(inp + head)
        assert math.isclose(
            item["EH"],
            item["input"] + item["head"] + 2 * item["input_head_dot"],
            rel_tol=1e-5,
            abs_tol=1e-20,
        )
        item["Backbone"] = 0.0
        for k, p in m.named_parameters():
            eh = k == "model.embed_tokens.weight"
            g = inp + head if eh else p.grad
            if not eh:
                item["Backbone"] += square(g)
            a = g.detach().cpu()
            if k not in total:
                total[k] = a.clone()
            else:
                total[k].add_(a)
        for k in ("EH", "Backbone"):
            d[k] += item[k]
        groups.append(item)
        del head, inp, g, a
    agg = {"EH": 0.0, "Backbone": 0.0}
    for k, t in total.items():
        agg["EH" if k == "model.embed_tokens.weight" else "Backbone"] += square(t)
    assert min(*d.values(), *agg.values()) > 0
    c = {k: agg[k] / d[k] for k in agg}
    ratio = agg["EH"] / agg["Backbone"]
    assert math.isclose(
        ratio, d["EH"] / d["Backbone"] * c["EH"] / c["Backbone"], rel_tol=1e-10
    )
    dump(
        f"gradient_S{step}.json",
        dict(
            step=step,
            native_check=check,
            tokens=den,
            groups=groups,
            trajectories=streams,
            sum_group_energy=d,
            aggregate_energy=agg,
            coherence=c,
            eh_share=agg["EH"] / sum(agg.values()),
            ratio=ratio,
            seconds=time.monotonic() - start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


def crossed(target):
    m = load(target)
    other = load(450 - target)
    result = []
    for r in records:
        signals = {}
        for step, model in [(target, m), (450 - target, other)]:
            with torch.no_grad():
                h = backbone(model, r, {})
            signals[step] = signal(model, h, r, False)[0]
            del h
        for source, signal_r in signals.items():
            length = math.sqrt(square(signal_r))
            for unit in (False, True):
                if unit and length == 0:
                    continue
                m.zero_grad(set_to_none=True)
                norms = {}
                handle = capture_final(m, norms)
                try:
                    h = backbone(m, r, norms)
                    h.backward(signal_r / length if unit else signal_r)
                finally:
                    handle.remove()
                energy = sum(
                    square(p.grad)
                    for k, p in m.named_parameters()
                    if k != "model.embed_tokens.weight"
                )
                result.append(
                    dict(
                        question=r["question"],
                        seed=r["seed"],
                        target=target,
                        source=source,
                        unit=unit,
                        raw_norm=length,
                        backbone_energy=energy,
                        hidden_energy=norms,
                    )
                )
                del h
    dump(f"vjp_S{target}.json", result)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    mode, step = sys.argv[1:]
    with measure(f"{mode}_{step}"):
        (natural if mode == "natural" else crossed)(int(step))
