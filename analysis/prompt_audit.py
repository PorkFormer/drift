"""Replay the frozen V1 single-turn text prompt path on the offline panel."""
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from transformers import AutoTokenizer

run = Path("runs/4128562")
sys.path.insert(0, str(run.resolve() / "source/verl"))
from verl.utils.chat_template import apply_chat_template, normalize_token_ids

cfg = yaml.safe_load((run / "resolved.yaml").read_text())
data = cfg["data"]
tok = AutoTokenizer.from_pretrained(cfg["actor_rollout_ref"]["model"]["path"], local_files_only=True)
panel = json.loads(Path("runs/4117563/panel.json").read_text())
for job in (4110708, 4117566):
    assert panel == json.loads(Path(f"runs/{job}/panel.json").read_text())


def encode(messages):
    return normalize_token_ids(apply_chat_template(
        tok, messages, tools=None, add_generation_prompt=True, tokenize=True,
        **data["apply_chat_template_kwargs"]))


def inspect(rows):
    assert all(len(row) == 1 and row[0]["role"] == "user" for row in rows)
    texts = [row[0]["content"] for row in rows]
    prefix = ("Solve the following math problem step by step. The last line of your response should be of the form "
              "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n")
    suffix = '\n\nRemember to put your answer on its own line after "Answer:".'
    matches = sum(t.startswith(prefix) and t.endswith(suffix) for t in texts)
    return dict(n=len(rows), full_instruction_matches=matches, unique=len(set(texts)),
                starts=Counter(t[:65] for t in texts).most_common(2),
                ends=Counter(t[-55:] for t in texts).most_common(2))


report = {}
val = set()
for i, path in enumerate([data["train_files"], *data["val_files"]]):
    rows = pq.read_table(path, columns=["prompt"])["prompt"].to_pylist()
    report[Path(path).name] = inspect(rows)
    if i:
        val.update(row[0]["content"] for row in rows)
    else:
        print(repr(tok.decode(encode(rows[0])))[:1100], flush=True)
for ds in sorted({r["dataset"] for r in panel}):
    group = [r for r in panel if r["dataset"] == ds]
    rows = [r["messages"] for r in group]
    ids = [encode(m) for m in rows]
    report[ds] = dict(**inspect(rows), online_matches=sum(m[0]["content"] in val for m in rows),
                      max_tokens=max(map(len, ids)), exact_ids=sum(
                          x == r["prompt_token_ids"] and len(x) <= data["max_prompt_length"]
                          for x, r in zip(ids, group)))
    print(repr(tok.decode(ids[0]))[:900], flush=True)
print(json.dumps(report, indent=2), flush=True)
Path("a100/results_s150_s200/trajectory_audit/prompts.json").write_text(json.dumps(report, indent=2)+"\n")
