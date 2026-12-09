"""Read Adam step storage records only. Moment tensors stay inside the zip."""

import collections
import io
import json
import pickle
import struct
import zipfile
from pathlib import Path

from common import HERE as here
from common import cfg, resolve, spec


class Metadata(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch" and name.endswith("Storage"):
            return name
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, shape, *args: (storage, offset, shape)
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        raise ValueError((module, name))

    def persistent_load(self, obj):
        return obj


out = {}
inputs = dict(cfg["checkpoints"])
for ck in spec.get("earlier", []):
    inputs[f"S{ck['step']}"] = dict(path=str(resolve(ck["path"])))
for label, c in inputs.items():
    actor = Path(c["path"]).parent
    counts = []
    for p in sorted(actor.glob("optim_world_size_*_rank_*.pt")):
        with zipfile.ZipFile(p) as z:
            prefix = p.stem + "/"
            data = Metadata(io.BytesIO(z.read(prefix + "data.pkl"))).load()
            state = data["state"]
            vals = set()
            for group in state.values():
                storage, offset, shape = group["step"]
                assert (
                    storage[1] == "FloatStorage"
                    and storage[4] == 1
                    and offset == 0
                    and not shape
                )
                vals.add(struct.unpack("<f", z.read(prefix + "data/" + storage[2]))[0])
            assert len(vals) == 1
            counts.append(
                dict(
                    rank=int(p.stem.split("_")[-1]), step=vals.pop(), states=len(state)
                )
            )
    assert (
        len(counts)
        == json.loads((actor / "fsdp_config.json").read_text())["world_size"]
    )
    out[label] = counts
(here / "optimizer_counts.json").write_text(json.dumps(out, indent=2))
