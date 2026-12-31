import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from a100 import policy_support as policy


class PolicySupport(unittest.TestCase):
    def test_path(self):
        self.assertFalse(policy.check_path({}, False, True))
        cfg = {"mask267": True}
        self.assertTrue(policy.check_path(cfg, True, False))
        for args in ((True, True), (False, False)):
            with self.assertRaises(RuntimeError):
                policy.check_path(cfg, *args)

    @patch("torch.distributed.get_rank")
    def test_policy(self, rank):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(output=tmp, mask267=True)
            rank.return_value = 0
            ids = torch.tensor([0, 151645, 151668])
            with self.assertRaises(ValueError):
                policy.apply(torch.zeros(3, 151936), ids+1, cfg)
            with self.assertRaises(ValueError):
                policy.apply(torch.zeros(3, 151669), ids, cfg)
            for dtype in (torch.float32, torch.bfloat16):
                raw = torch.randn(3, 151936, dtype=dtype)
                raw[:, 151669:] = 30
                x = raw.requires_grad_()
                ref = raw.detach()[:, :151669].float().requires_grad_()
                z = x * 1.
                policy.apply(z, ids, cfg)
                def terms(v):
                    logp = v.float().log_softmax(-1)
                    return logp.gather(1, ids[:, None]), -(logp.exp()*logp).sum(-1)
                a, b = terms(z), terms(ref)
                for left, right in zip(a,b):
                    torch.testing.assert_close(left,right)
                sum(t.sum() for t in a).backward()
                sum(t.sum() for t in b).backward()
                torch.testing.assert_close(x.grad[:, :151669], ref.grad.to(dtype))
                self.assertEqual(x.grad[:, 151669:].count_nonzero().item(), 0)
            with self.assertRaises(FileNotFoundError):
                policy.verify(Path(tmp))
            for i in range(8):
                rank.return_value = i
                policy.apply(raw.detach().clone(), ids, cfg)
                policy.apply(raw*1., ids, cfg)
            policy.verify(Path(tmp))
