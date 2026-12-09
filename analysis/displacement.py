import math
from collections import defaultdict
from contextlib import ExitStack

import torch
from common import band, cfg, paths, table, tensors
from modules import HEAD, component, summarize
from transformers import AutoConfig, AutoModelForCausalLM

groups = []
layers = []
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(paths["G"]))
keys = dict(model.named_parameters())
with ExitStack() as stack:
    handles = {role: tensors(p, stack) for role, p in paths.items()}
    for handle in handles.values():
        assert set(handle) == set(keys)
    for interval in ("PG", "GD"):
        a, b = interval
        bins = defaultdict(list)
        for key, t in keys.items():
            broad, layer, fine = component(key)
            if key == "lm_head.weight":
                broad = fine = "LM Head"
            if broad == HEAD and not cfg["checkpoints"]["G"]["tied"]:
                broad = fine = "Input Embedding"
            assert broad != "Other", key
            tags = {broad, fine, "Total"}
            if broad not in (HEAD, "Input Embedding", "LM Head"):
                tags.add("Backbone")
            if isinstance(layer, int):
                tags.update([band(layer), f"block_{layer}"])
            if key == "model.norm.weight":
                tags.add("Final Norm")
            av, bv = [handles[r][key].get_slice(key) for r in interval]
            assert av.get_shape() == bv.get_shape() == list(t.shape)
            stride = max(1, 4194304 // math.prod(t.shape[1:]))
            energies = []
            norms = []
            for i in range(0, t.shape[0], stride):
                start = av[i : i + stride].cuda().float()
                delta = bv[i : i + stride].cuda().float() - start
                energies.append(delta.double().square().sum().item())
                norms.append(start.double().square().sum().item())
            row = dict(
                n=t.numel(), energy=math.fsum(energies), start_norm_sq=math.fsum(norms)
            )
            assert math.isfinite(row["energy"])
            for tag in tags:
                bins[tag].append(row)
        total = math.fsum(r["energy"] for r in bins["Total"])
        n = sum(r["n"] for r in bins["Total"])
        for tag, rs in sorted(bins.items()):
            target = layers if tag.startswith("block_") else groups
            target.append(
                dict(interval=interval, module=tag, **summarize(rs, n, total))
            )
table("parameter_displacement.csv", groups)
table("layer_displacement.csv", layers)
