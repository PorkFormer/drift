"""Submission order tests. No scheduler interaction."""
import unittest
from scripts.v2_gate import campaign_plan, ARMS


class MaskGate(unittest.TestCase):
    def test_order(self):
        start = ["4132931", "4132943", "4137296"]
        self.assertEqual(campaign_plan(start)[1][3], ARMS[2])
        args = ["--insert-mask267", *start]
        for expected in ("mask267", ARMS[2], ARMS[3]):
            ids, order, inserted = campaign_plan(args)
            self.assertTrue(inserted)
            self.assertEqual(order[len(ids)], expected)
            args.append(str(5000000+len(ids)))
        ids, order, _ = campaign_plan(args)
        self.assertEqual(len(ids), len(order))
        self.assertEqual([name for name in order if name in ARMS], list(ARMS))
        for invalid in (start[:-1], start + [start[-1]], start + ["oops"]):
            with self.assertRaises(ValueError):
                campaign_plan(["--insert-mask267", *invalid])
