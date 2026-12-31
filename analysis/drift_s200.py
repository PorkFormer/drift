"""Post-process immutable HF/FSDP snapshots and per-update receipts, outside the training manifest."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

from a100.site import ROOT, RUN, SOURCE
from scripts.drift_gate import segments, metrics as joined_metrics

OUT = ROOT / "a100/results_s150_s200"
ARMS = ("vanilla", "spectral_soft", "scalar_matched")
WINDOWS = [(i, i + 10) for i in range(150, 200, 10)] + [(150, 170), (150, 200)]
KEY = "model.embed_tokens.weight"


def load(p):
    return json.loads(p.read_text())


def records(p):
    return list(map(json.loads, p.read_text().splitlines()))


def save_csv(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def embedding(path):
    import torch
    from safetensors import safe_open

    from a100.train import verify_source
    from a100.weights import lineage

    lineage(path)
    verify_source(path, initial=not path.is_relative_to(ROOT / "runs"))
    actor = path / "actor"
    hf = actor / "huggingface"
    index = hf / "model.safetensors.index.json"
    file = hf / (load(index)["weight_map"][KEY] if index.exists() else "model.safetensors")
    if not file.exists() and path.is_relative_to(ROOT / "runs") and load(
        path.parents[1] / "filter_config.json"
    ).get("cumulative"):
        # No HF export. The layout and redundant tied copy are checked below.
        x = torch.empty((151936, 2560), dtype=torch.float32)
        native_only = True
    else:
        with safe_open(file, framework="pt") as h:
            x = h.get_tensor(KEY)
        native_only = False
    if x.dtype != torch.float32 or tuple(x.shape) != (151936, 2560):
        raise ValueError("expected FP32 tied embedding")
    start = 0
    for rank in range(8):
        state = torch.load(
            actor / f"model_world_size_8_rank_{rank}.pt",
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
        v = state[KEY]
        local = v.to_local()
        end = start + len(local)
        if (
            v.dtype != x.dtype
            or v.placements != (torch.distributed.tensor.Shard(0),)
            or tuple(v.shape) != tuple(x.shape)
            or v.device_mesh.mesh.tolist() != list(range(8))
            or not torch.isfinite(local).all()
            or (not native_only and not torch.equal(local, x[start:end]))
            or (
                "lm_head.weight" in state and not torch.equal(local, state["lm_head.weight"].to_local())
            )
        ):
            raise ValueError(f"bad rank {rank}: {path}")
        if native_only:
            x[start:end].copy_(local)
        start = end
        del state, v, local
    if start != len(x):
        raise ValueError("partial E/H")
    digest = hashlib.sha256(memoryview(x.numpy())).hexdigest()
    return x.to(device="cuda", dtype=torch.float64), digest


def decompose(d):
    import torch

    gram = d.T @ d
    energy = d.square().sum().item()
    eig, vec = torch.linalg.eigh(gram)
    v = vec[:, -1].contiguous()
    projected = d @ v
    e1 = projected.dot(projected).item()
    err = (gram @ v - eig[-1] * v).norm().item() / e1
    if not (
        energy > 0
        and err < 1e-9
        and math.isclose(e1, eig[-1].item(), rel_tol=1e-10)
        and math.isclose(energy, eig.sum().item(), rel_tol=1e-10)
    ):
        raise ArithmeticError("invalid Gram decomposition")
    return dict(
        fro=math.sqrt(energy),
        energy=energy,
        sigma1=math.sqrt(e1),
        E1=e1,
        Erest=energy - e1,
        rho=e1 / energy,
        relative_gap=(e1 - eig[-2].item()) / e1,
        residual=err,
    ), v


def spectrum(root):
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    test = torch.arange(35, device="cuda", dtype=torch.double).reshape(7, 5).sin()
    check, _ = decompose(test)
    assert math.isclose(check["sigma1"], torch.linalg.svdvals(test)[0].item(), rel_tol=1e-10)
    torch.cuda.synchronize()
    print("SVD_ORACLE_PASS", torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    if root == RUN:
        tag = "history_4037340"
        windows = [(150, 200)]
        counts = {
            int(row["step"]): int(row["adam_step"])
            for row in csv.DictReader((ROOT / "a100/evidence/checkpoint_inventory.csv").open())
            if row["run_id"].startswith("job-4037340")
        }
        updates = []
    else:
        c = load(root / "completed.json")
        parts = segments(root, SOURCE)
        if c["phase"] == "restore":
            origin = Path(c["resume_source"]).parents[1]
            proof = load(origin / "completed.json")
            if (
                proof["phase"] != "noop"
                or Path(proof["resume_source"]) != SOURCE
                or proof["implementation"] != c["implementation"]
            ):
                raise ValueError("restore is not a continuation of S150 noop")
        elif len(parts) == 1 and (
            c["phase"] not in ("formal", "smoke") or not c["initial"] or Path(c["resume_source"]) != SOURCE
        ):
            raise ValueError("must be an independent arm from S150")
        tag = f"{c['phase']}_{c['rule']['kind']}_{root.name}"
        windows = WINDOWS if c["phase"] == "formal" else [(150, 156)]
        if c.get("cumulative"):
            windows = [(a, b) for a, b in windows if b <= c["stop_step"]]
        updates = [r for part in parts for r in records(part / "updates.jsonl")]
        if c["phase"] == "restore":
            updates = records(origin / "updates.jsonl") + updates
            windows = [(150, 152), (152, 153), (150, 153)]
        counts = {150: 2400}
        for i, r in enumerate(updates, 2401):
            if r["global_optimizer_update"] != i or r["optimizer_step_skipped"]:
                raise ValueError("bad update sequence")
            counts[r["ppo_outer_step"]] = i
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    weights = {}
    provenance = []
    for s in sorted(set(itertools.chain(*windows))):
        p = SOURCE if s == 150 else root / f"checkpoints/global_step_{s}"
        if s == 152 and root != RUN and c["phase"] == "restore":
            p = Path(c["resume_source"])
        weights[s], digest = embedding(p)
        provenance.append(dict(step=s, path=str(p), fp32_sha256=digest, adam=counts[s]))
        print("verified E/H", s, digest)
    save_csv(out / "snapshots.csv", provenance)
    results = []
    pairs = []
    vectors = {}
    norms = {}
    for a, b in windows:
        net = weights[b] - weights[a]
        row, v = decompose(net)
        if root != RUN and c.get("cumulative"):
            from transformers import AutoTokenizer
            if not results:
                tok = AutoTokenizer.from_pretrained(SOURCE / "actor/huggingface", local_files_only=True)
                missing = sorted(set(range(net.shape[0])) - set(tok.get_vocab().values()))
                if missing != list(range(151669, 151936)):
                    raise ValueError("changed Qwen tokenizer coverage")
            sub = net[151669:]
            row["unmapped_energy_share"] = sub.square().sum().item()/row["energy"]
            row["unmapped_top1_share"] = (sub @ v).square().sum().item()/row["E1"]
        np.save(out / f"right_{a}_{b}.npy", v.cpu().numpy())
        key = (a, b)
        previous = None
        for (i, j), other in vectors.items():
            cosine = net.flatten().dot((weights[j] - weights[i]).flatten()).item() / (
                row["fro"] * norms[i, j]
            )
            align = abs(v.dot(other).item())
            pairs.append(dict(a=i, b=j, c=a, d=b, abs_right_cosine=align, net_cosine=cosine))
            if j == a:
                previous = align
        vectors[key] = v
        norms[key] = row["fro"]
        n = counts[b] - counts[a]
        steps = [r["norm_fro_actual"] for r in updates if a < r["ppo_outer_step"] <= b]
        if updates and len(steps) != n:
            raise ValueError("step mismatch")
        ss = math.fsum(t * t for t in steps)
        path = math.fsum(steps)
        results.append(
            dict(
                start=a,
                end=b,
                span=b - a,
                updates=n,
                **row,
                prev_abs_right_cosine=previous,
                path_length=path or None,
                net_over_path=row["fro"] / path if path else None,
                energy_over_sum_sq=row["energy"] / ss if ss else None,
                weighted_pair_cosine=(row["energy"] - ss) / (path * path - ss)
                if path * path > ss
                else None,
            )
        )
        print(tag, results[-1])
    save_csv(out / "windows.csv", results)
    if pairs:
        save_csv(out / "alignment.csv", pairs)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for ax, field in zip(axes.flat, ["energy", "sigma1", "rho", "Erest"]):
        ax.bar([f"{x['start']}–{x['end']}" for x in results], [x[field] for x in results], color="#16756d")
        ax.set_title(field)
        ax.tick_params(axis="x", labelrotation=25)
    fig.suptitle(tag + " | FP32 tied E/H net displacement")
    fig.savefig(out / "windows.png", dpi=140)
    plt.close(fig)


def plot(df, x, fields, file, title):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        (len(fields) + 1) // 2, 2, figsize=(12, 2.2 * ((len(fields) + 1) // 2)), layout="constrained"
    )
    for ax, field in zip(axes.flat, fields):
        s = df[[x, field]].dropna()
        ax.plot(s[x], s[field], color="#11675c", marker="." if len(s) < 60 else None, lw=1.1)
        ax.set_title(field, fontsize=10)
        ax.grid(alpha=0.2)
        if not s.empty and s[x].max() >= (155 if x == "step" else 2465):
            lo, hi = (155, 175) if x == "step" else (2465, 2800)
            ax.axvspan(lo, min(s[x].max(), hi), color="#dd9933", alpha=0.12)
        if field == "rho_proposed":
            ax.axhline(0.8, ls="--", color="#b43531")
        if s.empty:
            ax.text(0.5, 0.5, "Unavailable", ha="center", transform=ax.transAxes)
    if len(fields) % 2:
        axes.flat[-1].set_visible(False)
    fig.suptitle(title + "  /  " + x)
    fig.savefig(file, dpi=145)
    plt.close(fig)


def update_table(part):
    import pandas as pd

    u = pd.read_csv(part / "update_metrics.csv")
    if "spectral_nonconvergence" not in u:
        u["spectral_nonconvergence"] = u.status.eq("spectral_nonconvergence")
    if "norm_spectral_minus_scalar" not in u:
        if not (
            u.rho_proposed.lt(0.8).all()
            and u.spectral_estimation_valid.all()
            and not u.filter_triggered.any()
        ):
            raise ValueError("missing counterfactuals")
        u["norm_spectral_minus_scalar"] = 0.0
        u["norm_actual_minus_proposed"] = u.write_error_fro
        u["distance_source"] = "inferred_identity_below_threshold"
    else:
        u["distance_source"] = "same_candidate"
    return u


def training(root):
    import pandas as pd

    historical = root == RUN
    if historical:
        tag = "history_4037340"
        source = root / "job-4037340-ULqW6x"
    else:
        c = load(root / "completed.json")
        tag = f"{c['phase']}_{c['rule']['kind']}_{root.name}"
        source = root
    out = OUT / tag
    out.mkdir(exist_ok=True, parents=True)
    parts = [source] if historical else segments(root, SOURCE)
    metrics = {
        "actor/entropy": "entropy",
        "actor/loss": "loss",
        "critic/rewards/mean": "reward",
        "response_length/mean": "length",
        "response_length/clip_ratio": "truncation",
        "val-core/math_dapo/acc/mean@1": "val_math_dapo",
        "val-core/aime2025/acc/mean@1": "val_aime2025",
        "perf/throughput": "throughput",
        "timing_s/step": "step_s",
        "train/num_gen_batches": "generation_batches",
    }
    steps = pd.DataFrame(
        [
            dict(step=m["step"], **{name: m["data"].get(k) for k, name in metrics.items()})
            for m in joined_metrics(parts)
            if 150 <= m["step"] <= 200
        ]
    )
    if steps.step.duplicated().any():
        raise ValueError("duplicate PPO step")
    steps["effective_groups"] = float("nan")
    if not historical:
        u = pd.concat([update_table(part) for part in parts], ignore_index=True)
        start = 2400 if len(parts) == 2 else c["resume_updates"]
        count = 800 if len(parts) == 2 else c["actual_updates"]
        if (
            not u.global_optimizer_update.tolist()
            == list(range(start + 1, start + 1 + count))
            or not (u.ppo_outer_step == (u.global_optimizer_update - 1) // 16 + 1).all()
            or u.optimizer_step_skipped.any()
            or not (u.groupby("ppo_outer_step").size() == 16).all()
            or not (u.write_error_fro <= u.write_error_bound).all()
        ):
            raise ValueError("unverified updates")
        if not (u.groupby("ppo_outer_step").nonzero_advantage_group_rate.nunique() == 1).all():
            raise ValueError("inconsistent outer metrics")
        steps["effective_groups"] = steps.step.map(
            u.groupby("ppo_outer_step").nonzero_advantage_group_rate.first()
        )
        fields = [
            "rho_proposed",
            "sigma1_proposed",
            "E1_proposed",
            "Erest_proposed",
            "norm_fro_proposed",
            "norm_fro_filtered",
            "norm_fro_actual",
            "filter_triggered",
            "reduction_fraction",
            "power_iterations",
            "spectral_estimation_residual",
            "spectral_nonconvergence",
            "filter_ms",
            "collective_ms",
            "norm_spectral_minus_scalar",
            "norm_actual_minus_proposed",
        ]
        u.to_csv(out / "per_update.csv", index=False)
        if c.get("cumulative"):
            tails = records(root / "im_end.jsonl")
            if [r["step"] for r in tails] != list(range(c["resume_step"]+1, c["stop_step"]+1)):
                raise ValueError("incomplete im_end observations")
            signals = pd.json_normalize(tails, sep="_").drop(columns=["actor_examples", "entropy_examples"], errors="ignore")
            signals = signals.merge(steps, on="step", validate="one_to_one")
            signals.to_csv(out / "im_end.csv", index=False)
            plot(signals, "step", ["generated_all_continued_rate", "actor_all_continued_rate",
                 "actor_long_continued_rate", "actor_capped_continued_rate", "actor_all_tail_ppo_share",
                 "actor_all_tail_abs_adv_share", "actor_all_tail_positive", "actor_all_tail_negative",
                 "entropy_all_tail_entropy", "entropy_all_other_entropy", "reward", "truncation"],
                 out / "im_end.png", tag + " | tokens after <|im_end|>")
            plot(signals, "step", ["generated_all_unmapped_share", "actor_all_unmapped_share",
                 "actor_all_unmapped_ppo_share", "actor_all_unmapped_abs_adv_share",
                 "actor_all_unmapped_positive", "actor_all_unmapped_negative",
                 "actor_capped_unmapped_suffix_all", "actor_capped_dominant_suffix",
                 "entropy_all_unmapped_entropy", "entropy_all_mapped_entropy", "reward", "truncation"],
                 out / "unmapped.png", tag + " | IDs absent from tokenizer")
            fields = ["rho_step", "rho_cum_before", "rho_cum_after", "sigma1_step", "sigma1_cum_before",
                      "sigma1_cum_after", "cumulative_residual_energy", "normalized_projection",
                      "spectral_budget", "excess", "delta", "correction_norm", "norm_step_candidate",
                      "norm_step_actual", "step_amplification", "norm_cum_candidate", "norm_cum_actual",
                      "filter_ms", "collective_ms", "norm_spectral_minus_scalar"]
        plot(u, "global_optimizer_update", fields, out / "per_update.png", tag)
        grouped = u.groupby("ppo_outer_step")
        means = grouped[fields].mean().rename_axis("step").reset_index()
        means["rho_max"] = grouped.rho_proposed.max().values
        means["sigma1_max"] = grouped.sigma1_proposed.max().values
        means["valid_count"] = grouped.spectral_estimation_valid.sum().values
        means["trigger_count"] = grouped.filter_triggered.sum().values
        means.to_csv(out / "per_step.csv", index=False)
        plot(means, "step", fields, out / "per_step.png", tag + " | means of updates")
        u[u.ppo_outer_step.between(155, 175)].to_csv(out / "focus.csv", index=False)
        observed = [part for part in parts if load(part / "completed.json").get("ppo_spectrum")]
        if observed:
            from a100.ppo_spectrum import verify_steps
            for part in observed:
                verify_steps(part, load(part / "completed.json"))
            net = pd.DataFrame([row for part in observed for row in records(part / "ppo_spectrum.jsonl")])
            net.to_csv(out / "ppo_spectrum.csv", index=False)
            plot(net.rename(columns={"ppo_outer_step": "step"}), "step",
                 ["ppo_rho", "ppo_sigma1", "ppo_E1", "ppo_Erest", "ppo_energy", "ppo_right_cosine",
                  "ppo_coherence", "ppo_net_over_path", "ppo_relative_gap", "ppo_analysis_ms"],
                 out / "ppo_spectrum.png", tag + " | actual PPO displacement")
        hits = u[u.filter_triggered]
        print(tag, "first trigger", None if hits.empty else hits.iloc[0].global_optimizer_update)
    steps.to_csv(out / "training.csv", index=False)
    steps[steps.step % 10 == 0].to_csv(out / "milestones.csv", index=False)
    plot(steps, "step", list(metrics.values()) + ["effective_groups"], out / "training.png", tag)
    print(tag, steps[["step", "entropy", "truncation", "val_math_dapo"]].tail(2), flush=True)


def evaluate(root):
    import numpy as np

    from a100.compare import read
    from a100.site import sha

    meta, sets = read(root)
    if (root / "source/a100/tails.py").exists():
        from analysis.im_end import evaluate as im_end
        im_end(root, OUT / ("eval_" + root.name))
    out = OUT / ("eval_" + root.name)
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    for panel, rows in sets.items():
        values = np.array(rows)
        draws = np.random.default_rng(42).integers(len(rows), size=(10000, len(rows)))
        boot = values[draws].mean(axis=1)
        results[panel] = {
            name: dict(
                mean=float(values[:, i].mean()), ci95=np.quantile(boot[:, i], [0.025, 0.975]).tolist()
            )
            for i, name in enumerate(("pass@1", "length", "truncation", "valid"))
        }
        ids = [
            p["question_id"]
            for p in load(root / "panel.json")
            if (p["dataset"] == "MATH500") == (panel == "MATH128")
        ]
        save_csv(
            out / (panel + ".csv"),
            [
                dict(question_id=q, pass1=v[0], length=v[1], truncation=v[2], valid=v[3])
                for q, v in zip(ids, values, strict=True)
            ],
        )
    files = sorted((root / "generations/checkpoint").glob("*.json"))
    if len(files) != 752:
        raise ValueError("expected 752 outputs")
    (out / "generations.sha256").write_text("".join(f"{sha(f)}  {f.relative_to(ROOT)}\n" for f in files))
    print(results)
    (out / "scores.json").write_text(json.dumps(dict(meta=meta, results=results), indent=2))


def overview(paths):
    """One row per arm. Counts come from receipts, wall time from Slurm."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    summaries = []
    history = OUT / "history_4037340" / "right_150_200.npy"
    hist = np.load(history) if history.exists() else None
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    for root in paths:
        c = load(root / "completed.json")
        tag = f"{c['phase']}_{c['rule']['kind']}_{root.name}"
        dest = OUT / tag
        u = pd.read_csv(dest / "per_update.csv")
        outer = pd.read_csv(dest / "training.csv")
        windows = pd.read_csv(dest / "windows.csv")
        long = windows.iloc[-1]
        if long["start"] != 150 or long["end"] != c["stop_step"]:
            raise ValueError("incomplete window")
        parts = segments(root, SOURCE)
        total_seconds = 0
        for part in parts:
            elapsed = (OUT / (part.name + ".accounting")).read_text().strip()
            state, seconds, tres = elapsed.split("|")
            if state != "COMPLETED" or not any(
                k.startswith("gres/gpu") and k.endswith("=8") for k in tres.split(",")
            ):
                raise ValueError(elapsed)
            total_seconds += int(seconds)
        arm = c["rule"]["kind"]
        t = outer[outer.step > 150]
        summaries.append(
            dict(
                arm=arm,
                job=root.name,
                jobs=",".join(part.name for part in parts),
                actual_updates=len(u),
                gpu_hours=8 * total_seconds / 3600,
                mean_step_throughput=t.throughput.mean(),
                max_rho=u.rho_proposed.max(),
                mean_rho=u.rho_proposed.mean(),
                sigma_max=u.sigma1_proposed.max(),
                tail_mean=u.Erest_proposed.mean(),
                net_rho=long.rho,
                abs_cosine_vs_historical_150_200=float(
                    abs(hist @ np.load(dest / f"right_150_{c['stop_step']}.npy"))
                )
                if hist is not None
                else None,
                first_trigger_step=u.loc[u.filter_triggered, "ppo_outer_step"].min(),
                first_trigger_update=u.loc[u.filter_triggered, "global_optimizer_update"].min(),
                energy_ratio=long.energy_over_sum_sq,
                trigger_rate=u.filter_triggered.mean(),
                mean_reduction=u.reduction_fraction.mean(),
                max_written_delta=u.norm_actual_minus_proposed.max(),
                max_method_distance=u.norm_spectral_minus_scalar.max(),
                nonconverged=int(u.spectral_nonconvergence.sum()),
                filter_p50=u.filter_ms.median(),
                filter_p95=u.filter_ms.quantile(0.95),
                filter_seconds=u.filter_ms.sum() / 1000,
            )
        )
        for ax, v in zip(
            axes.flat,
            ["rho_proposed", "sigma1_proposed", "Erest_proposed", "entropy", "reward", "truncation"],
        ):
            df, x = (
                (u, "global_optimizer_update")
                if v in u.columns and v in ("rho_proposed", "sigma1_proposed", "Erest_proposed")
                else (t, "step")
            )
            ax.plot(df[x], df[v], label=arm, lw=1.35, marker="." if x == "step" else None)
            ax.set_title(v)
            ax.set_xlabel(x)
            ax.grid(alpha=0.2)
    if len({load(r / "completed.json")["phase"] for r in paths}) != 1:
        raise ValueError("mixed stages")
    axes[0, 0].axhline(0.8, ls="--", color="black")
    axes[0, 0].legend()
    phase = c["phase"]
    fig.savefig(OUT / (phase + "_overview.png"), dpi=150)
    save_csv(OUT / (phase + "_overview.csv"), summaries)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    x = np.arange(len(paths))
    for i, (field, label) in enumerate(
        [
            ("mean_rho", "Mean single update"),
            ("max_rho", "Max single update"),
            ("net_rho", "Net displacement"),
        ]
    ):
        bars = ax.bar(
            x + 0.23 * (i - 1),
            [s[field] for s in summaries],
            0.22,
            label=label,
            color=["#6388ab", "#214369", "#00856d"][i],
        )
        ax.bar_label(bars, fmt="%.3f")
    ax.set_ylim(0, 1.13)
    ax.set_xticks(x, [s["arm"] for s in summaries])
    ax.axhline(0.8, ls="--", color="#bc3d35", label="Single-update threshold")
    ax.legend(ncols=2, loc="upper center")
    ax.set_ylabel("Top-1 energy fraction")
    ax.set_title(f"S150–S{c['stop_step']} | {c['hardware'][0]}")
    fig.savefig(OUT / (phase + "_concentration.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("training", "spectrum", "evaluate", "overview"))
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    if args.mode == "overview":
        return overview([p.resolve(strict=True) for p in args.paths])
    for path in args.paths:
        globals()[args.mode](path.resolve(strict=True))


if __name__ == "__main__":
    main()
