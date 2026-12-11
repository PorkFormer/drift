"""Free generation for matched shrinkage and each single-role midpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory

import worker

from .resources import measure
from .settings import checkpoints, panel_file
from .settings import output as here

for a, b in ((0.5, 0.5), (0.5, 0.0), (0.0, 0.5)):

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
