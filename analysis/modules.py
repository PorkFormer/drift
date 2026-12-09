"""Qwen3 parameter families and physical displacement statistics."""

import math
import re

HEAD = "Shared Embedding / Head"


def component(key):
    if key == "model.embed_tokens.weight":
        return HEAD, "outside", HEAD
    if key == "model.norm.weight":
        return "Normalization", "outside", "Normalization"
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", key)
    if not m:
        return "Other", "outside", "Other"
    layer, name = int(m[1]), m[2]
    if name in (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ):
        return "Normalization", layer, "Normalization"
    if name in ["self_attn." + p + "_proj" for p in ("q", "k", "v", "o")]:
        return "Attention", layer, name.split(".")[1]
    if name in ["mlp." + p + "_proj" for p in ("gate", "up", "down")]:
        return "MLP", layer, name.split(".")[1]
    return "Other", layer, "Other"


def summarize(rows, n_all, d_all):
    n = sum(x["n"] for x in rows)
    d = math.fsum(x["energy"] for x in rows)
    start = math.fsum(x["start_norm_sq"] for x in rows)
    share = d / d_all if d_all else None
    return dict(
        n=n,
        parameter_fraction=n / n_all,
        energy=d,
        start_norm_sq=start,
        share=share,
        rms=math.sqrt(d / n),
        relative=math.sqrt(d / start) if start else None,
        concentration=share / (n / n_all) if share is not None else None,
    )
