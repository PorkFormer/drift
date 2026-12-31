"""Real 8-shard FP32 reconstruction versus the original same-step safetensors."""
from pathlib import Path
import torch
from safetensors import safe_open
from a100.site import ROOT
from a100.weights import prepare, EMBED

path = ROOT / "runs/4128562/checkpoints/global_step_160"
folder = prepare(path, Path.cwd(), force_merge=True)
with safe_open(path / "actor/huggingface/model.safetensors", framework="pt") as a, \
        safe_open(folder / "model.safetensors", framework="pt") as b:
    assert a.keys() == b.keys() and EMBED in a.keys()
    for k in a.keys():
        left, right = a.get_tensor(k), b.get_tensor(k)
        assert left.dtype == right.dtype == torch.float32
        assert torch.equal(left.view(torch.int32), right.view(torch.int32)), k
    print("FP32_ROUNDTRIP_PASS", len(a.keys()), path)
