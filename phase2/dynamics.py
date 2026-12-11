"""Direct adjacent-update dot products on checkpoint slices (compute node)."""

import csv
import json
import math
from collections import defaultdict
from contextlib import ExitStack
from socket import gethostname

from safetensors import safe_open

from .settings import checkpoints as paths
from .settings import output as here

assert gethostname().split(".")[0] not in ("th-hpc4-ln0", "th-hpc4-ln1")
steps = sorted(paths)


def write(name, rows):
    with (here / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


with ExitStack() as stack:
    maps = {}
    for s, p in paths.items():
        maps[s] = {}
        for file in sorted(p.glob("*.safetensors")):
            h = stack.enter_context(safe_open(str(file), framework="pt"))
            for k in h.keys():
                assert k not in maps[s]
                maps[s][k] = h
        assert json.loads((p / "config.json").read_text())["tie_word_embeddings"]
    assert (
        all(set(v) == set(maps[0]) for v in maps.values())
        and "lm_head.weight" not in maps[0]
    )
    accum = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for k in sorted(maps[0]):
        module = "EH" if k == "model.embed_tokens.weight" else "Backbone"
        slices = [maps[s][k].get_slice(k) for s in steps]
        shape = slices[0].get_shape()
        stride = max(1, 1048576 // math.prod(shape[1:]))
        for i in range(0, shape[0], stride):
            prev = slices[0][i : i + stride].float().cuda().reshape(-1)
            last = None
            for pos, h in enumerate(slices[1:]):
                val = h[i : i + stride].float().cuda().reshape(-1)
                delta = (val - prev).double()
                row = accum[steps[pos], steps[pos + 1], module]
                row[0] += val.numel()
                row[1] += delta.dot(delta).item()
                row[2] += prev.double().square().sum().item()
                if last is not None:
                    row[3] += delta.dot(last).item()
                prev, last = val, delta
rows = []
for (a, b, k), (n, e, norm, dot) in sorted(accum.items()):
    prev = accum.get((a - (b - a), a, k))
    total = sum(accum[a, b, m][1] for m in ("EH", "Backbone"))
    rows.append(
        dict(
            start=a,
            end=b,
            module=k,
            count=n,
            energy=e,
            share=e / total,
            rms=math.sqrt(e / n),
            relative=math.sqrt(e / norm),
            dot=dot if prev else None,
            cosine=dot / math.sqrt(prev[1] * e) if prev else None,
            c_time=1 + 2 * dot / (prev[1] + e) if prev else None,
        )
    )
write("b256_direct.csv", rows)
