"""Read checkpoint headers, scalar counters and small training state only."""

import argparse
import collections
import csv
import datetime
import io
import json
import pickle
import struct
import zipfile
from pathlib import Path

from .site import COMMIT, FIRST, RUN, sha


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


def adam(path):
    with zipfile.ZipFile(path) as z:
        prefix = next(n[:-8] for n in z.namelist() if n.endswith("/data.pkl"))
        state = Metadata(io.BytesIO(z.read(prefix + "data.pkl"))).load()["state"]
        steps, types = set(), set()
        for entry in state.values():
            storage, offset, shape = entry["step"]
            if storage[1] != "FloatStorage" or offset or shape or storage[4] != 1:
                raise ValueError("unexpected Adam step storage")
            steps.add(struct.unpack("<f", z.read(prefix + "data/" + storage[2]))[0])
            types.update(entry[k][0][1] for k in ("exp_avg", "exp_avg_sq"))
        if len(steps) != 1 or len(types) != 1:
            raise ValueError("inconsistent moments")
        step = steps.pop()
        if not step.is_integer():
            raise ValueError("invalid Adam counter")
        return int(step), types.pop(), len(state)


def inspect(path, run, attempt, metrics, onset):
    import torch

    actor = path / "actor"
    step = int(path.name.split("_")[-1])
    world = json.loads((actor / "fsdp_config.json").read_text())
    n = world["world_size"]
    row = dict(
        run_id=attempt.name,
        path=str(path),
        step=step,
        saved_utc=datetime.datetime.fromtimestamp(
            path.stat().st_mtime, datetime.timezone.utc
        ).isoformat(),
        config_sha256=sha(run / "train.yaml"),
        resolved_sha256=sha(attempt / "resolved.yaml"),
        checkout=COMMIT,
        original_commit="UNKNOWN",
        same_lineage="4027247->4037340",
        gen_batch=256 if run == RUN else 768,
        world_size=n,
        fsdp=world["FSDP_version"],
        checkpoint_stage="uncertain"
        if not onset or step not in metrics
        else ("pre_anomaly" if step < onset else "post_anomaly"),
        onset=onset or "UNKNOWN",
        resume_integrity="partial_resume",
        restore_test="NOT_RUN",
        rollout_state="UNKNOWN",
    )
    files = {}
    for kind in ("model", "optim", "extra_state"):
        parts = [actor / f"{kind}_world_size_{n}_rank_{rank}.pt" for rank in range(n)]
        files[kind] = [f for f in parts if f.is_file() and f.stat().st_size]
        row[kind] = len(files[kind])
    row.update(
        adam_step="UNKNOWN",
        moment_dtype="UNKNOWN",
        states_per_rank="UNKNOWN",
        scheduler_epoch="UNKNOWN",
        rng="UNKNOWN",
        samples_yielded="UNKNOWN",
        model_storage="UNKNOWN",
        data_pt=(path / "data.pt").is_file(),
        error="",
    )
    try:
        if row["model"] == n:
            types = set()
            for file in files["model"]:
                with zipfile.ZipFile(file) as z:
                    pkl = z.read(next(k for k in z.namelist() if k.endswith("/data.pkl")))
                    types.update(
                        k
                        for k in ("FloatStorage", "BFloat16Storage", "HalfStorage")
                        if b"torch\n" + k.encode() + b"\n" in pkl
                    )
            row["model_storage"] = "+".join(sorted(types)) or "UNKNOWN"
        if row["optim"] == n:
            (counts,) = {adam(file) for file in files["optim"]}
            row["adam_step"], row["moment_dtype"], row["states_per_rank"] = counts
        if row["extra_state"] == n:
            saved = [torch.load(f, map_location="cpu", weights_only=False) for f in files["extra_state"]]
            (epoch,) = {s["lr_scheduler"]["last_epoch"] for s in saved}
            (rng,) = {"+".join(sorted(s["rng"])) for s in saved}
            row.update(scheduler_epoch=epoch, rng=rng)
        if row["data_pt"]:
            data = torch.load(path / "data.pt", map_location="cpu", weights_only=False)
            sampler = data["_snapshot"]["_main_snapshot"]["_sampler_iter_state"]
            if (
                data["_steps_since_snapshot"]
                or sampler["samples_yielded"] != sampler["sampler_iter_state"]["yielded"]
            ):
                raise ValueError("inconsistent loader snapshot")
            row["samples_yielded"] = sampler["samples_yielded"]
        if min(row[k] for k in files) != n or not row["data_pt"] or row["scheduler_epoch"] != step:
            raise ValueError("incomplete snapshot or schedule mismatch")
    except Exception as exc:
        row["error"] = repr(exc)
    for k in (
        "actor/entropy",
        "critic/rewards/mean",
        "response_length/mean",
        "response_length/clip_ratio",
        "train/dynamic_sampling_accept_rate",
        "val-core/math_dapo/acc/mean@1",
        "val-core/aime2025/acc/mean@1",
    ):
        row[k] = metrics.get(step, {}).get(k, "UNKNOWN")
    return row


def main(out):
    runs = [(FIRST, FIRST / "job-4027247-GtGASi"), (RUN, RUN / "job-4037340-ULqW6x")]
    logs = [
        {r["step"]: r["data"] for r in map(json.loads, (a / "metrics.jsonl").read_text().splitlines())}
        for _, a in runs
    ]
    # Retrospective marker for this trajectory only. Never used by the controller.
    onset = next(
        (
            i
            for i in sorted(logs[1])
            if all(
                logs[1].get(j, {}).get("response_length/clip_ratio", 0) >= 0.10 for j in range(i, i + 5)
            )
        ),
        None,
    )
    rows = []
    for (run, attempt), metrics in zip(runs, logs):
        for p in sorted(
            (run / "checkpoints").glob("global_step_*"), key=lambda p: int(p.name.split("_")[-1])
        ):
            row = inspect(p, run, attempt, metrics, onset)
            print(p.name, row["adam_step"], row["error"], flush=True)
            rows.append(row)
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(r["error"] for r in rows):
        raise RuntimeError("inventory incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
