"""Run E1 using the original decoder; select source by E, W and B role."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import worker

from .conditions import conditions, name
from .resources import measure
from .settings import checkpoints, panel_file
from .settings import output as here


def main(start, mode, e, w, b):
    assert (start, mode, e, w, b) in set(conditions())
    paths = {"G": checkpoints[start], "D": checkpoints[300]}
    for path in paths.values():
        assert json.loads((path / "config.json").read_text())["tie_word_embeddings"]

    def origin(_, key):
        if key == "model.embed_tokens.weight":
            return "GD"[e]
        if key == "lm_head.weight":
            return "GD"[w]
        assert key.startswith("model.layers.") or key == "model.norm.weight", key
        return "GD"[b]

    with measure(name(start, mode, e, w, b)), TemporaryDirectory(dir=here) as temp:
        worker.run(
            name(start, mode, e, w, b),
            Path(temp),
            False,
            tied_output=mode == "tied",
            sources=paths,
            select=origin,
            output=here,
            panel_file=panel_file,
        )


if __name__ == "__main__":
    s, mode, e, w, b = sys.argv[1:]
    main(int(s), mode, int(e), int(w), int(b))
