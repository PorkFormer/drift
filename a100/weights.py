"""Strict offline inputs for the single audited FSDP1/DTensor lineage."""

import csv
import hashlib
import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from .site import COMMIT, CONFIG_SHA, ROOT, SOURCE

EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"


def lineage(path):
    path = path.resolve(strict=True)
    with Path(__file__).with_name("evidence").joinpath("checkpoint_inventory.csv").open() as stream:
        historical = {Path(r["path"]) for r in csv.DictReader(stream) if not r["error"]}
    current = path
    seen = set()
    while current not in historical:
        if (
            current in seen
            or current.parent.name != "checkpoints"
            or not current.is_relative_to(ROOT / "runs")
        ):
            raise ValueError("checkpoint outside audited lineage")
        seen.add(current)
        root = current.parents[1]
        meta = json.loads((root / "filter_config.json").read_text())
        step = int(current.name.removeprefix("global_step_"))
        if not (
            current.name == f"global_step_{step}"
            and Path(meta["output"]).resolve() == root
            and meta["code_commit"] == COMMIT
            and meta["resolved_sha256"] == CONFIG_SHA
            and meta["source_checkpoint_step"] == 150
            and meta["resume_step"] < step <= meta["stop_step"]
        ):
            raise ValueError("unverified branch")
        current = Path(meta["resume_source"]).resolve(strict=True)
        if current.name != f"global_step_{meta['resume_step']}":
            raise ValueError("resume source step mismatch")
    if seen and current != SOURCE:
        raise ValueError("branch did not start at S150")
    return path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_hf(folder, expected):
    index = folder / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.exists() else None
    files = sorted(folder.glob("*.safetensors"))
    if not files or (mapping is None and [p.name for p in files] != ["model.safetensors"]):
        raise ValueError("missing weights or missing shard index")
    if mapping is not None and set(mapping.values()) != {p.name for p in files}:
        raise ValueError("HF shard file set mismatch")
    found = {}
    for file in files:
        with safe_open(file, framework="pt") as tensors:
            for key in tensors.keys():
                item = tensors.get_slice(key)
                if (
                    key in found
                    or key not in expected
                    or tuple(item.get_shape()) != tuple(expected[key])
                    or item.get_dtype() not in ("F32", "BF16")
                ):
                    raise ValueError(f"invalid HF tensor {key}")
                found[key] = file.name
    if found.keys() != expected.keys() or (mapping is not None and mapping != found):
        raise ValueError("HF key coverage or index mismatch")
    return found


def native_match(actor, folder, mapping):
    """Compare each native row range, including the redundant tied head if saved."""
    from torch.distributed.tensor import DTensor

    with ExitStack() as stack:
        handles = {
            name: stack.enter_context(safe_open(folder / name, framework="pt"))
            for name in set(mapping.values())
        }
        offsets = dict.fromkeys(mapping, 0)
        native_hashes = {}
        for rank in range(8):
            path = actor / f"model_world_size_8_rank_{rank}.pt"
            state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if set(state) - {HEAD} != mapping.keys():
                raise ValueError(f"rank {rank} key mismatch")
            for key, name in mapping.items():
                value = state[key]
                ref = handles[name].get_slice(key)
                if not (
                    isinstance(value, DTensor)
                    and value.placements == (torch.distributed.tensor.Shard(0),)
                    and list(value.shape) == ref.get_shape()
                    and value.dtype == torch.float32
                    and value.device_mesh.mesh.tolist() == list(range(8))
                ):
                    raise ValueError(f"rank {rank} unsupported layout {key}")
                local = value.to_local()
                start = offsets[key]
                stop = start + local.shape[0]
                target = ref[start:stop]
                if not torch.equal(local.to(target.dtype), target) or not torch.isfinite(target).all():
                    raise ValueError(f"rank {rank} HF/native mismatch {key}")
                if key == EMBED and HEAD in state and not torch.equal(local, state[HEAD].to_local()):
                    raise ValueError("native head differs from embedding")
                offsets[key] = stop
            native_hashes[path.name] = digest(path)
            print("verified native rank", rank, flush=True)
            del state
        if any(offsets[k] != handles[name].get_slice(k).get_shape()[0] for k, name in mapping.items()):
            raise ValueError("incomplete row coverage")
    return native_hashes


def merge_fp32(actor, folder):
    """Reconstitute Qwen FP32 weights without verl model_merger's BF16 downcast."""
    from safetensors.torch import save_file
    for src in (actor / "huggingface").iterdir():
        if src.is_file() and src.suffix in (".json", ".txt", ".jinja") and not src.name.endswith(".index.json"):
            shutil.copyfile(src, folder / src.name)
    merged, offsets = {}, {}
    for rank in range(8):
        state = torch.load(actor / f"model_world_size_8_rank_{rank}.pt", map_location="cpu",
                           weights_only=False, mmap=True)
        for key, value in state.items():
            if key == HEAD:
                continue
            if (value.dtype != torch.float32 or value.placements != (torch.distributed.tensor.Shard(0),)
                    or value.device_mesh.mesh.tolist() != list(range(8))):
                raise ValueError(f"unexpected shard {key}")
            local = value.to_local()
            if not rank:
                merged[key] = torch.empty(tuple(value.shape), dtype=torch.float32)
                offsets[key] = 0
            merged[key].narrow(0, offsets[key], len(local)).copy_(local)
            offsets[key] += len(local)
        del state, value, local
    if any(offsets[k] != len(v) for k, v in merged.items()):
        raise ValueError("incomplete FP32 reconstruction")
    save_file(merged, folder / "model.safetensors", metadata={"format": "pt"})


# Keep the temporary export alive for the evaluator, including model loading.
_TEMP_HF = []


def prepare(checkpoint, out, force_merge=False):
    from transformers import AutoConfig, AutoModelForCausalLM

    from .train import verify_source

    path = lineage(checkpoint)
    verify_source(path, initial=not path.is_relative_to(ROOT / "runs"))
    actor = path / "actor"
    original = actor / "huggingface"
    folder = original
    if force_merge or not any(original.glob("*.safetensors")):
        folder = out / "merged_hf"
        if folder.resolve().is_relative_to(path) or (out / "source/BASE").read_text().strip() != COMMIT:
            raise ValueError("unsafe merge destination or wrong verl version")
        temporary = tempfile.TemporaryDirectory(prefix="fp32-", dir=out)
        _TEMP_HF.append(temporary)
        folder = Path(temporary.name)
        merge_fp32(actor, folder)
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    if (
        cfg.model_type != "qwen3"
        or not cfg.tie_word_embeddings
        or (cfg.vocab_size, cfg.hidden_size) != (151936, 2560)
    ):
        raise ValueError("wrong model or untied weights")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("expected physical weight tying")
    expected = {k: tuple(t.shape) for k, t in model.state_dict().items() if k != HEAD}
    mapping = inspect_hf(folder, expected)
    native = native_match(actor, folder, mapping)
    record = dict(
        checkpoint=str(path),
        hf=str(folder),
        merged=folder != original,
        temporary_fp32=folder != original,
        verl=COMMIT,
        tensors=len(mapping),
        native_sha256=native,
        hf_sha256={p.name: digest(p) for p in folder.iterdir() if p.is_file()},
    )
    (out / "weights.json").write_text(json.dumps(record, indent=2))
    return folder
