"""Partition measured E/H displacement energy using tokenizer membership and fixed right vectors."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from a100.site import ROOT, SOURCE

BASE = ROOT / "a100/results_s150_s200"
TARGET = "model.embed_tokens.weight"


def extract(snapshot, indices):
    root = Path(snapshot["path"]) / "actor"
    offset = 0
    chunks = []
    digest = hashlib.sha256()
    for r in range(8):
        path = root / f"model_world_size_8_rank_{r}.pt"
        state = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        w = state[TARGET]
        assert w.dtype == torch.float32 and tuple(w.shape) == (151936, 2560)
        assert w.placements == (torch.distributed.tensor.Shard(0),)
        assert w.device_mesh.mesh.tolist() == list(range(8))
        x = w.to_local().contiguous()
        digest.update(memoryview(x.numpy()))
        end = offset + len(x)
        select = indices[(indices >= offset) & (indices < end)]
        if len(select):
            chunks.append(x[select-offset].double())
        offset = end
        del state, w, x
    assert offset == 151936 and digest.hexdigest() == snapshot["fp32_sha256"]
    print("verified", snapshot["step"], digest.hexdigest(), flush=True)
    return torch.cat(chunks)


def partition(folder):
    tok = AutoTokenizer.from_pretrained(SOURCE/"actor/huggingface", local_files_only=True)
    ids = sorted(set(range(151936)) - set(tok.get_vocab().values()))
    assert ids == json.loads((BASE/"trajectory_audit/unmapped_ids.json").read_text())
    assert ids == list(range(151669,151936))
    digits = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
    assert all(len(x) == 1 for x in digits)
    indices = torch.tensor([x[0] for x in digits]+[151643,151645]+ids)
    assert len(set(indices.tolist())) == len(indices)
    with (folder/"snapshots.csv").open() as f:
        weights = {int(r["step"]):extract(r, indices) for r in csv.DictReader(f)}
    rows = []
    with (folder/"windows.csv").open() as f:
        for r in csv.DictReader(f):
            a, b = int(r["start"]), int(r["end"])
            d = weights[b] - weights[a]
            v = torch.from_numpy(np.load(folder/f"right_{a}_{b}.npy", allow_pickle=False)).double()
            assert abs(v.norm().item()-1) < 1e-8
            for label, part in (("digit",d[:10]),("eos",d[10:11]),("im_end",d[11:12]),("unmapped",d[12:])):
                e = part.square().sum().item()
                e1 = (part @ v).square().sum().item()
                fraction = e/float(r["energy"])
                first = e1/float(r["E1"])
                assert 0 <= first <= 1 and 0 <= fraction <= 1
                rows.append(dict(start=a, end=b, group=label, rows=len(part), energy=e, share=fraction,
                                 top1_energy=e1, top1_share=first, per_row_ratio=fraction*151936/len(part)))
    with (folder/"row_energy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("ROW_ENERGY_PASS", folder)


if __name__ == "__main__":
    partition(BASE/"formal_vanilla_4112496")
