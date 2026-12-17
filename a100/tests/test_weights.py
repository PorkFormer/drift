import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from a100.weights import EMBED, inspect_hf, lineage


class Inputs(unittest.TestCase):
    def test_incomplete_and_mislabelled(self):
        expected = {EMBED: (3, 2), "norm": (2,)}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            with self.assertRaises(ValueError):
                lineage(path)
            with self.assertRaises(ValueError):
                inspect_hf(path, expected)
            file = path / "model.safetensors"
            for state in (
                {EMBED: torch.ones(3, 2)},
                {EMBED: torch.ones(2, 2), "norm": torch.ones(2)},
                {EMBED: torch.ones(3, 2, dtype=torch.int32), "norm": torch.ones(2)},
            ):
                save_file(state, file)
                with self.assertRaises(ValueError):
                    inspect_hf(path, expected)
            save_file({EMBED: torch.ones(3, 2), "norm": torch.ones(2)}, file)
            self.assertEqual(set(inspect_hf(path, expected)), set(expected))
            file.unlink()
            save_file({EMBED: torch.ones(3, 2)}, path / "a.safetensors")
            save_file({"norm": torch.ones(2)}, path / "b.safetensors")
            index = path / "model.safetensors.index.json"
            index.write_text(
                json.dumps(dict(weight_map={EMBED: "b.safetensors", "norm": "a.safetensors"}))
            )
            with self.assertRaises(ValueError):
                inspect_hf(path, expected)
            index.write_text(
                json.dumps(dict(weight_map={EMBED: "a.safetensors", "norm": "b.safetensors"}))
            )
            self.assertEqual(set(inspect_hf(path, expected)), set(expected))

    def test_crossed_receipts(self):
        from a100.compare import read
        from a100.site import sha

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            receipt = folder / "weights.json"
            receipt.write_text(json.dumps(dict(checkpoint="S150", hf="A")))
            meta = dict(checkpoint="S200", hf="A", weights=sha(receipt))
            (folder / "evaluation.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                read(folder)
            receipt.write_text("{}")
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                read(folder)
