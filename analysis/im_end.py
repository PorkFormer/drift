"""Measure continuation after the actual special ID, using frozen raw generation records."""
import csv
import json
from pathlib import Path

from a100.compare import read
from a100.site import ROOT
from a100.tails import Literal, measure, groups


def evaluate(path, out):
    meta, _ = read(path)
    from transformers import AutoTokenizer
    from a100.site import SOURCE
    literal = Literal(AutoTokenizer.from_pretrained(SOURCE/"actor/huggingface", local_files_only=True).get_vocab())
    rows = []
    for f in sorted((path / "generations/checkpoint").glob("*.json")):
        rec = json.loads(f.read_text())
        r = measure(rec["token_ids"], literal=literal)
        if r["length"] != rec["length"] or r["capped"] != rec["cap"]:
            raise ValueError("wrong token count")
        r.update(dataset=rec["dataset"], question=rec["question_id"], seed=rec["seed"],
                 correct=int(rec["correct"]), finish=rec["finish"])
        rows.append(r)
    if len(rows) != 752:
        raise ValueError("incomplete panel")
    result = dict(job=path.name, checkpoint=meta["checkpoint"], panel=meta["panel"], **groups(rows))
    result["datasets"] = {k: groups([r for r in rows if r["dataset"] == k]) for k in sorted({r["dataset"] for r in rows})}
    out.mkdir(parents=True, exist_ok=True)
    (out/"im_end.json").write_text(json.dumps(result, indent=2))
    with (out/"im_end.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path.name, result["all"], result["long"], result["capped"], flush=True)


if __name__ == "__main__":
    for j in ("4110708", "4117563", "4117566"):
        evaluate(ROOT / "runs" / j, ROOT / "a100/results_s150_s200" / ("eval_"+j))
