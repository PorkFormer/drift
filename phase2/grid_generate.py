"""Free generation for matched shrinkage and each single-role midpoint."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .settings import checkpoints, panel_file
from .settings import output as here

POINTS = ((0.5, 0.5), (0.5, 0.0), (0.0, 0.5))


def generate(a, b):
    import worker
    from .resources import measure

    def origin(_, key):
        fraction = a if key in ("model.embed_tokens.weight", "lm_head.weight") else b
        return "G" if fraction == 0 else fraction

    with measure(f"grid_{a}_{b}"), TemporaryDirectory(dir=here) as dest:
        worker.run(
            f"grid_a{a}_b{b}",
            Path(dest),
            False,
            tied_output=True,
            sources={"G": checkpoints[150], "D": checkpoints[300]},
            select=origin,
            output=here,
            panel_file=panel_file,
        )


def main():
    if len(sys.argv) == 3:
        generate(*map(float, sys.argv[1:]))
        return

    panel = json.loads(panel_file.read_text())
    expected = {f"{row['question_id']}_{seed}.json" for row in panel for seed in row["seeds"]}
    for a, b in POINTS:
        condition = f"grid_a{a}_b{b}"
        records = here / "generations" / condition
        if expected and {p.name for p in records.glob("*.json")} == expected:
            print(f"{condition} already complete", flush=True)
            continue
        # Process exit releases the CUDA context before the next engine starts.
        subprocess.run(
            [sys.executable, "-u", "-m", "phase2.grid_generate", str(a), str(b)],
            check=True,
        )


if __name__ == "__main__":
    main()
