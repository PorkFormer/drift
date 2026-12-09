"""Snapshot scheduler allocation time including setup and failed attempts."""

import csv
import re
import subprocess

from common import HERE as here

jobs = (here / "gpu_jobs.txt").read_text().split()
p = subprocess.run(
    [
        "sacct",
        "-X",
        "-n",
        "-P",
        "-j",
        ",".join(jobs),
        "--format=JobID,State,ElapsedRaw,AllocTRES,NodeList",
    ],
    check=True,
    stdout=subprocess.PIPE,
    universal_newlines=True,
)

rows = []
for line in p.stdout.splitlines():
    job, state, secs, tres, node = line.split("|")[:5]
    g = re.search(r"gres/gpu(?::[^=,]+)?=(\d+)", tres)
    n = int(g[1]) if g else 0
    rows.append(
        dict(
            job=job,
            state=state,
            node=node,
            seconds=int(secs or 0),
            gpus=n,
            gpu_hours=int(secs or 0) * n / 3600,
        )
    )
with (here / "gpu_hours.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
