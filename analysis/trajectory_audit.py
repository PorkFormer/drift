"""Audit raw generations. Diagnostic thresholds are descriptive, never training rules."""
import csv
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from a100.site import ROOT, SOURCE
from a100.tails import EOS, IM_END
from a100.compare import read


def stats(a):
    a = np.asarray(a, dtype="<i4")
    grams = np.lib.stride_tricks.sliding_window_view(a, 16)
    unique = len(set(x.tobytes() for x in grams))
    freq = max(Counter(a.tolist()).values()) / len(a)
    return 1-unique/len(grams), freq


def loop(a):
    # Longest exact periodic span at least 128 tokens long with >=4 complete cycles.
    a = np.asarray(a, dtype="<i4")
    best, period = 0, 0
    for p in range(1, min(256, len(a)//4)+1):
        different = np.flatnonzero(a[p:] != a[:-p])
        n = int(np.diff(np.concatenate(([-1], different, [len(a)-p]))).max())-1+p
        if n >= max(128, 4*p) and n > best:
            best, period = n, p
    return best, period


def features(r, tok):
    a = r["token_ids"]
    if not r["cap"] and a[-1] == EOS:
        a = a[:-1]
    if len(a) < 1024:
        return {}
    head, _ = stats(a[:1024])
    tail, freq = stats(a[-1024:])
    span, period = loop(a[-1024:])
    text = tok.decode(a[-1024:], skip_special_tokens=False)
    nonspace = re.sub(r"\s", "", text)
    return dict(empty_tail=not text, head_dup=head, tail_dup=tail, single_share=freq, span=span, period=period,
                exact=span > 0, repeat=tail >= .5, extreme=tail >= .9, dominant=freq >= .5,
                digits=sum(c.isdigit() for c in nonspace)/max(1,len(nonspace)),
                suffix_box="\\boxed" in text, example=text[-150:])


def summarize(rows):
    if not rows:
        return {"n":0}
    result = dict(n=len(rows))
    for field in ("unmapped_present","unmapped_tail_all","unmapped_tail_most","empty_tail","repeat","extreme","dominant","exact","invalid","correct","im_end","suffix_box"):
        result[field] = sum(int(r[field]) for r in rows)
    for field in ("head_dup","tail_dup","single_share","digits"):
        result[field] = np.median([r[field] for r in rows]).item()
    result["repeat_or_exact"] = sum(r["repeat"] or r["exact"] for r in rows)
    result["head_repeat"] = sum(r["head_dup"] >= .5 for r in rows)
    result["unmapped_tokens"] = sum(r["unmapped"] for r in rows)
    result["unmapped_fraction"] = result["unmapped_tokens"]/sum(r["length"] for r in rows)
    starts = [r["first_unmapped"] for r in rows if r["unmapped_present"]]
    result["median_first_unmapped"] = float(np.median(starts)) if starts else None
    result["digit_or_dominant"] = sum(r["digits"]>=.9 or r["dominant"] for r in rows)
    result["mostly_digits"] = sum(r["digits"] >= .9 for r in rows)
    return result


def main():
    assert loop([9]*1024) == (1024,1)
    assert loop([1,2,3,4]*256) == (1024,4)
    assert loop(list(range(1024))) == (0,0)
    assert stats(list(range(1024)))[0] == 0
    dest = ROOT / "a100/results_s150_s200/trajectory_audit"
    dest.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(SOURCE/"actor/huggingface", local_files_only=True)
    from transformers import AutoConfig
    size = AutoConfig.from_pretrained(SOURCE/"actor/huggingface",local_files_only=True).vocab_size
    missing = np.ones(size, dtype=bool)
    missing[list(tok.get_vocab().values())] = False
    absent = np.flatnonzero(missing).tolist()
    print("vocabulary", size, len(tok), len(absent), min(absent), max(absent), flush=True)
    assert not tok.decode(absent, skip_special_tokens=False)
    assert not tok.decode(absent, skip_special_tokens=True)
    (dest/"unmapped_ids.json").write_text(json.dumps(absent))
    final, panels = {}, {}
    for step, job in [(150, "4110708"),(170, "4117563"),(200, "4117566")]:
        root = ROOT / "runs" / job
        meta, _ = read(root)
        entries = {}
        for path in sorted((root/"generations/checkpoint").glob("*.json")):
            r = json.loads(path.read_text())
            assert r["cap"] == (r["length"] == 8192) and r["length"] == len(r["token_ids"])
            row = {k:r[k] for k in ("dataset","question_id","seed","correct","invalid","cap","finish","length")}
            row.update(step=step, job=job, im_end=IM_END in r["token_ids"], **features(r,tok))
            ids = np.asarray(r["token_ids"])
            assert ids.min() >= 0 and ids.max() < size
            mask = missing[ids]
            index = np.flatnonzero(mask)
            row.update(unmapped_present=bool(index.size), first_unmapped=int(index[0])+1 if index.size else None,
                       unmapped=int(mask.sum()), unmapped_tail_all=bool(mask[-1024:].all()),
                       unmapped_tail_most=bool(mask[-1024:].mean() >= .9))
            entries[path.name] = row
        assert len(entries) == 752
        panels[step] = entries
        rows = list(entries.values())
        caps = [r for r in rows if r["cap"]]
        long = [r for r in rows if not r["cap"] and r["length"] >= 4096]
        out = dict(implementation=meta["implementation"], panel=meta["panel"], capped=summarize(caps),
                   long_stopped=summarize(long), math=summarize([r for r in caps if r["dataset"] == "MATH500"]),
                   aime=summarize([r for r in caps if r["dataset"] != "MATH500"]),
                   repeat=summarize([r for r in caps if r["repeat"] or r["exact"]]),
                   rest=summarize([r for r in caps if not (r["repeat"] or r["exact"])]))
        out["uncapped_any_unmapped"] = sum(r["unmapped_present"] for r in rows if not r["cap"])
        out["unmapped_by_1024"] = []
        for i in range(8):
            out["unmapped_by_1024"].append(sum(r["first_unmapped"] is not None and
                                             r["first_unmapped"] <= 1024*(i+1) for r in caps))
        final[step] = out
        print(step, out["capped"], out["long_stopped"], flush=True)
        for r in (max(caps,key=lambda r:r["span"]),max(caps,key=lambda r:r["single_share"]),
                  min(caps,key=lambda r:r["tail_dup"])):
            print(r["question_id"],r["seed"],r["span"],r["period"],repr(r["example"]),flush=True)
        if step > 150:
            assert set(entries) == set(panels[150]) and out["panel"] == final[150]["panel"]
            new = [r for key,r in entries.items() if r["cap"] and not panels[150][key]["cap"]]
            out["new_caps_vs_150"] = summarize(new)
        with (dest/f"S{step}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[k for k in caps[0] if k!="example"], extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        (dest/"summary.json").write_text(json.dumps(final, indent=2))
    assert len({r["implementation"] for r in final.values()}) == 1


if __name__ == "__main__":
    main()
