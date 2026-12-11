"""Generate 8 S150 responses for each of eight fixed MATH questions."""

import json
import random
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

import worker
from protocol import seed, verifier

from .resources import measure
from .settings import checkpoints, panel_file
from .settings import output as here

out = here / "pilot"
out.mkdir(exist_ok=True)

panel = json.loads(panel_file.read_text())
questions = random.Random(42).sample([p for p in panel if p["dataset"] == "MATH500"], 8)
for p in questions:
    p["seeds"] = [seed(p["question_id"], i) for i in range(8)]
(out / "panel.json").write_text(json.dumps(questions))
with measure("pilot"), TemporaryDirectory(dir=out) as tmp:
    worker.run(
        "S150",
        Path(tmp),
        False,
        tied_output=True,
        sources={"G": checkpoints[150], "D": checkpoints[150]},
        select=lambda condition, key: "G",
        output=out,
        panel_file=out / "panel.json",
    )
score = verifier()
records = []
for p in questions:
    group = []
    for s in p["seeds"]:
        r = json.loads(
            (out / "generations" / "S150" / f"{p['question_id']}_{s}.json").read_text()
        )
        prompt = p["prompt_token_ids"]
        response = r["token_ids"]
        reward = score(solution_str=r["text"], ground_truth=p["ground_truth"])["score"]
        reward += min(0, (8192 - 1638 - len(response)) / 1638)
        group.append(
            dict(
                question=p["question_id"],
                seed=s,
                ids=prompt + response,
                attention_mask=[1] * (len(prompt) + len(response)),
                response_mask=[0] * len(prompt) + [1] * len(response),
                prompt_length=len(prompt),
                reward=reward,
                correct=bool(r["correct"]),
            )
        )
    rewards = [r["reward"] for r in group]
    for r in group:
        r["advantage"] = (r["reward"] - statistics.mean(rewards)) / (
            statistics.stdev(rewards) + 1e-6
        )
    records.extend(group)
temp = out / "fixed.json.tmp"
temp.write_text(json.dumps(records))
temp.replace(out / "fixed.json")
