"""Read-only response diagnostics. Never decode away the special marker."""
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np

IM_END = 151645
EOS = 151643
CAP = 8192


class Literal:
    """Qwen byte-level BPE preserves the ASCII delimiters, including at piece boundaries."""

    def __init__(self, vocab):
        self.pieces = np.full(max(151936, max(vocab.values())+1), "�", dtype=object)
        self.unmapped = np.ones(len(self.pieces), dtype=bool)
        self.unmapped[list(vocab.values())] = False
        self.starts = np.zeros(len(self.pieces), dtype=bool)
        for text, index in vocab.items():
            if index not in (IM_END, EOS):
                self.pieces[index] = text
                self.starts[index] = "<" in text

    def end(self, valid):
        if not self.starts[valid].any():
            return None
        pieces = self.pieces[valid]
        text = "".join(pieces)
        matches = [(text.find(k), k) for k in ("<im_end>", "<|im_end|>") if k in text]
        if not matches:
            return None
        pos, marker = min(matches)
        ends = np.cumsum([len(t) for t in pieces])
        return int(ends.searchsorted(pos+len(marker)))


_cache = (None, None)


def literal_detector(tokenizer):
    global _cache
    if _cache[0] is not tokenizer:
        _cache = (tokenizer, Literal(tokenizer.get_vocab()))
    return _cache[1]


def measure(ids, mask=None, *, loss=None, advantage=None, entropy=None, literal=None):
    """Positions are zero based in valid response tokens. Exclude the first marker."""
    ids = np.asarray(ids, dtype=np.int64)
    keep = slice(None) if mask is None else np.asarray(mask, dtype=bool)
    valid = ids[keep]
    missing = literal.unmapped[valid] if literal is not None else (valid >= 151669)
    locations = np.flatnonzero(missing)
    positions = np.flatnonzero(valid == IM_END)
    n = len(valid)
    first = int(positions[0]) if len(positions) else None
    cut = first + 1 if first is not None else n
    tail = valid[cut:]
    literal_end = literal.end(valid) if literal is not None else None
    text_cut = literal_end+1 if literal_end is not None else n
    row = dict(unmapped=len(locations), first_unmapped=int(locations[0]) if len(locations) else None,
               unmapped_suffix=int(missing[-1024:].sum()), unmapped_suffix_all=n >= 1024 and bool(missing[-1024:].all()),
               dominant_suffix=n >= 1024 and bool(np.unique(valid[-1024:], return_counts=True)[1].max() >= 512),
               literal_end=literal_end, literal_tail=n-text_cut, length=n, capped=n == CAP, markers=len(positions), first=first,
               tail=len(tail), tail_other=int(np.count_nonzero((tail != EOS) & (tail != IM_END))),
               terminal_eos=bool(n and valid[-1] == EOS))
    if loss is not None:
        use = np.asarray(loss, dtype=bool)[keep]
        adv = np.asarray(advantage)[keep]
        selected = adv[cut:][use[cut:]]
        unknown = adv[missing & use]
        row.update(unmapped_ppo=len(unknown), unmapped_positive=int((unknown > 0).sum()),
                   unmapped_negative=int((unknown < 0).sum()),
                   unmapped_abs_adv=float(np.abs(unknown).sum(dtype=float)))
        row.update(literal_tail_ppo=int(use[text_cut:].sum()), ppo=int(use.sum()), tail_ppo=len(selected), tail_positive=int((selected > 0).sum()),
                   tail_negative=int((selected < 0).sum()), tail_abs_adv=float(np.abs(selected).sum(dtype=float)),
                   abs_adv=float(np.abs(adv[use]).sum(dtype=float)))
    if entropy is not None:
        values = np.asarray(entropy)[keep]
        row.update(unmapped_entropy_sum=float(values[missing].sum(dtype=float)), entropy_sum=float(values.sum(dtype=float)), tail_entropy_sum=float(values[cut:].sum(dtype=float)))
    return row


def ratio(x, n):
    return x/n if n else None


def summarize(rows):
    def total(key):
        return sum(r[key] for r in rows)

    def avg(key, group):
        return ratio(sum(r[key] for r in group), len(group))

    found = [r for r in rows if r["markers"]]
    continued = [r for r in rows if r["tail_other"]]
    other = [r for r in rows if not r["tail_other"]]
    first = [r["first_unmapped"] for r in rows if r["first_unmapped"] is not None]
    info = dict(unmapped=total("unmapped"), with_unmapped=len(first),
                median_first_unmapped=float(np.median(first)) if first else None,
                unmapped_share=ratio(total("unmapped"), total("length")),
                unmapped_suffix_all=total("unmapped_suffix_all"), dominant_suffix=total("dominant_suffix"),
                literal_count=sum(r["literal_end"] is not None for r in rows),
                literal_tail=total("literal_tail"), trajectories=len(rows), response_tokens=total("length"), with_marker=len(found),
                continued=len(continued), repeated=sum(r["markers"] > 1 for r in rows),
                continued_rate=ratio(len(continued), len(rows)), continued_given_marker=ratio(len(continued), len(found)),
                tail_tokens=total("tail"), tail_other=total("tail_other"),
                tail_share=ratio(total("tail"), total("length")),
                mean_tail_if_continued=avg("tail", continued), cap_if_continued=avg("capped", continued),
                cap_other=avg("capped", other))
    if rows:
        for key in ("reward", "correct"):
            if key in rows[0]:
                info[key+"_continued"] = avg(key, continued)
                info[key+"_other"] = avg(key, other)
        if "ppo" in rows[0]:
            info.update(unmapped_ppo=total("unmapped_ppo"),
                        unmapped_ppo_share=ratio(total("unmapped_ppo"), total("ppo")),
                        unmapped_positive=total("unmapped_positive"), unmapped_negative=total("unmapped_negative"),
                        unmapped_abs_adv_share=ratio(total("unmapped_abs_adv"), total("abs_adv")),
                        literal_tail_ppo=total("literal_tail_ppo"), ppo=total("ppo"), tail_ppo=total("tail_ppo"),
                        tail_ppo_share=ratio(total("tail_ppo"), total("ppo")),
                        tail_positive=total("tail_positive"), tail_negative=total("tail_negative"),
                        tail_abs_adv_share=ratio(total("tail_abs_adv"), total("abs_adv")))
        if "entropy_sum" in rows[0]:
            info.update(unmapped_entropy=ratio(total("unmapped_entropy_sum"), total("unmapped")),
                        mapped_entropy=ratio(total("entropy_sum")-total("unmapped_entropy_sum"), total("length")-total("unmapped")),
                        tail_entropy=ratio(total("tail_entropy_sum"), total("tail")),
                        other_entropy=ratio(total("entropy_sum")-total("tail_entropy_sum"),
                                            total("length")-total("tail")))
    return info


def groups(rows):
    return dict(all=summarize(rows), long=summarize([r for r in rows if r["length"] >= CAP//2]),
                capped=summarize([r for r in rows if r["capped"]]))


def watch(trainer, batch, cfg, candidate=None, entropy=None):
    if not cfg.get("cumulative"):
        return
    start = time.perf_counter()
    if (trainer.tokenizer.convert_tokens_to_ids("<|im_end|>"), trainer.tokenizer.eos_token_id) != (IM_END, EOS):
        raise ValueError("unexpected Qwen special token IDs")
    root, step = Path(cfg["output"]), int(trainer.global_steps)
    version = trainer._validate_rollout_policy_version(batch)
    if version != step-1:
        raise ValueError("stale rollout in tail diagnostics")
    actor = candidate is None and entropy is None
    stage = "actor" if actor else ("entropy" if entropy is not None else f"candidate_{candidate}")
    data = batch.batch
    ids = data["responses"].detach().cpu().numpy()
    masks = data["response_mask"].detach().bool().cpu().numpy()
    if ids.shape != masks.shape:
        raise ValueError("response mask shape mismatch")
    rewards = data["token_level_rewards"].detach().float().sum(-1).cpu().tolist() if entropy is None else None
    if actor:
        loss = data.get("ppo_response_mask", data["response_mask"]).detach().bool().cpu().numpy()
        adv = data["advantages"].detach().float().cpu().numpy()
    if entropy is not None:
        entropy = entropy.detach().float().cpu().numpy()
    rows, examples = [], []
    literal = literal_detector(trainer.tokenizer)
    for i, mask in enumerate(masks):
        row = measure(ids[i], mask, literal=literal, loss=loss[i] if actor else None, advantage=adv[i] if actor else None,
                      entropy=entropy[i] if entropy is not None else None)
        if cfg.get("mask267") and row["unmapped"]:
            raise ValueError("rollout emitted an unmapped ID")
        if cfg.get("train_stop_token_ids") and row["tail"]:
            raise ValueError("generated tokens after training stop marker")
        if rewards is not None:
            row.update(trajectory=str(batch.non_tensor_batch["trajectory_id"][i]), reward=rewards[i])
            if row["tail_other"] and len(examples) < 3:
                k = row["first"]
                examples.append(dict(trajectory=row["trajectory"], first=k,
                                     ids=ids[i][mask][max(0, k-16):k+49].tolist()))
        rows.append(row)
    dest = root / "im_end"
    dest.mkdir(exist_ok=True)
    if rewards is not None:
        with gzip.open(dest / f"{step}_{stage}.csv.gz", "xt", newline="", compresslevel=1) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = dict(step=step, version=version, stage=stage, examples=examples, **groups(rows))
    if entropy is not None:
        for subset in ("all", "long", "capped"):
            result[subset].pop("literal_count")
            result[subset].pop("literal_tail")
    result["elapsed_ms"] = 1000*(time.perf_counter()-start)
    with (dest / f"{step}_{stage}.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


def finish(cfg, step, metrics):
    if not cfg.get("cumulative"):
        return
    root = Path(cfg["output"])
    dest = root / "im_end"
    def load(name):
        return json.loads((dest / f"{step}_{name}.json").read_text())
    actor = load("actor")
    samples = [load(f"candidate_{i}") for i in range(1, int(metrics["train/num_gen_batches"])+1)]
    def combine(bucket):
        keys = ("unmapped", "with_unmapped", "unmapped_suffix_all", "dominant_suffix", "literal_count", "literal_tail", "trajectories", "response_tokens", "with_marker", "continued", "repeated", "tail_tokens", "tail_other")
        out = {k: sum(s[bucket][k] for s in samples) for k in keys}
        out["unmapped_share"] = ratio(out["unmapped"], out["response_tokens"])
        out["tail_share"] = ratio(out["tail_tokens"], out["response_tokens"])
        out["continued_rate"] = ratio(out["continued"], out["trajectories"])
        return out
    generated = {k: combine(k) for k in ("all", "long", "capped")}
    if (generated["all"]["trajectories"] != metrics["train/generated_trajectories"]
            or generated["all"]["response_tokens"] != metrics["train/generated_response_tokens"]):
        raise ValueError("incomplete dynamic sampling observations")
    ent = load("entropy") if (dest / f"{step}_entropy.json").exists() else None
    summary = dict(step=step, version=step-1, generated=generated, actor=actor, entropy=ent)
    with (root / "im_end.jsonl").open("a") as f:
        f.write(json.dumps(summary, allow_nan=False)+"\n")
