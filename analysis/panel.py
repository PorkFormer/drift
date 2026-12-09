import json
import random

import pyarrow.parquet as pq
from common import HERE, cfg, paths, resolve
from common import spec as config
from protocol import lock, seed, sha
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(paths["G"])
other = AutoTokenizer.from_pretrained(paths["D"])
panel = []
for name in ("MATH500", "AIME2024", "AIME2025"):
    spec = lock()["datasets"][name]
    source = resolve(config["datasets"][name])
    assert sha(source) == spec["sha256"]
    unique = {}
    for row in pq.read_table(source).to_pylist():
        messages = row["prompt"]
        truth = str(row["reward_model"]["ground_truth"])
        k = json.dumps(messages, sort_keys=True)
        if k in unique:
            assert unique[k]["ground_truth"] == truth and name == "AIME2024"
            continue
        pid = spec["first_id"] + len(unique)
        ids = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=False
        )
        assert ids == other.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=False
        )
        unique[k] = dict(
            dataset=name,
            question_id=pid,
            messages=messages,
            ground_truth=truth,
            prompt_token_ids=ids,
            seeds=[seed(pid, i) for i in range(cfg["samples"])],
        )
    assert len(unique) == spec["count"]
    rows = list(unique.values())
    if name == "MATH500":
        rows = sorted(
            random.Random(cfg["panel_seed"]).sample(rows, 128),
            key=lambda r: r["question_id"],
        )
    panel.extend(rows)
(HERE / "panel.json").write_text(json.dumps(panel, ensure_ascii=False))
