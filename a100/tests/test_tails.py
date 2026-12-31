import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from a100.tails import Literal, CAP, EOS, IM_END, finish, groups, measure, watch


class TailTests(unittest.TestCase):
    def test_padding_repeats_and_caps(self):
        self.assertEqual(measure([4, IM_END, 9], [1, 1, 0])["tail"], 0)
        self.assertEqual(measure([4, IM_END, EOS])["tail_other"], 0)
        self.assertEqual(measure([4, IM_END, 9], [1, 0, 1])["markers"], 0)
        self.assertEqual(measure([4, IM_END, IM_END, 9])["tail"], 2)
        self.assertEqual(measure([IM_END, 9, IM_END])["markers"], 2)
        self.assertEqual(measure([4, EOS, 9])["tail"], 0)
        rows = [measure([IM_END]+[9]*(CAP-1)), measure([4]*4096), measure([IM_END, EOS])]
        report = groups(rows)
        self.assertEqual(report["all"]["continued"], 1)
        self.assertEqual(report["long"]["trajectories"], 2)
        self.assertEqual(report["capped"]["continued_rate"], 1)
        self.assertIsNone(groups([])["all"]["tail_share"])

    def test_literal(self):
        dec = Literal({"Ġ<":1,"im":2,"_end":3,">":4,"|":5,"<|im_end|>":IM_END})
        for ids in ([1,2,3,4,8],[1,5,2,3,5,4,8]):
            row = measure(ids, literal=dec)
            self.assertEqual(row["literal_tail"], 1)
            self.assertEqual(row["markers"], 0)
        self.assertIsNone(measure([IM_END, 8], literal=dec)["literal_end"])

    def test_unmapped(self):
        vocab = Literal({"x":42,"eos":EOS, "end":IM_END})
        r = measure([151669,42,151935,EOS,151936-1], [0,1,1,1,1], loss=[0,1,1,1,0],
                    advantage=[1,1,-1,0,1], entropy=[0,1,3,1,5], literal=vocab)
        self.assertEqual((r["first_unmapped"], r["unmapped"], r["unmapped_ppo"]), (1,2,1))
        t = groups([r])["all"]
        self.assertEqual((t["unmapped_negative"], t["unmapped_entropy"], t["mapped_entropy"]), (1,4,1))
        self.assertTrue(measure([151700]*1024, literal=vocab)["unmapped_suffix_all"])
        self.assertFalse(measure([42]*1024, literal=vocab)["unmapped_suffix_all"])

    def test_dynamic_and_retained(self):
        class Tokenizer:
            eos_token_id = EOS
            def get_vocab(self):
                return {"<|im_end|>":IM_END}
            def convert_tokens_to_ids(self, s):
                return IM_END
        trainer = SimpleNamespace(global_steps=151, _validate_rollout_policy_version=lambda b: 150,
                                  tokenizer=Tokenizer())
        data = dict(responses=torch.tensor([[IM_END, 8, 7, 9], [5, 6, IM_END, EOS]]),
                    response_mask=torch.tensor([[1,1,1,1], [1,1,1,0]]),
                    ppo_response_mask=torch.tensor([[1,1,0,1], [1,1,1,0]]),
                    token_level_rewards=torch.tensor([[0.,0,0,1], [0.,0,-1,0]]),
                    advantages=torch.tensor([[1.,1,1,-1], [-1.,-1,-1,0]]))
        copy = {k: v.clone() for k, v in data.items()}
        batch = SimpleNamespace(batch=data, non_tensor_batch={"trajectory_id": ["q:0","q:1"]})
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(output=tmp, cumulative=True)
            with self.assertRaisesRegex(ValueError, "unmapped ID"):
                watch(trainer, batch, dict(cfg, mask267=True), candidate=1)
            with self.assertRaisesRegex(ValueError, "after training stop marker"):
                watch(trainer, batch, dict(cfg, train_stop_token_ids=[EOS, IM_END]), candidate=1)
            for i in (1, 2):
                watch(trainer, batch, cfg, candidate=i)
            watch(trainer, batch, cfg, entropy=torch.tensor([[0.,2,4,6],[1.,1,1,100]]))
            watch(trainer, batch, cfg)
            finish(cfg, 151, {"train/num_gen_batches":2, "train/generated_trajectories":4,
                              "train/generated_response_tokens":14})
            row = json.loads((Path(tmp)/"im_end.jsonl").read_text())
            self.assertEqual(row["generated"]["all"]["continued"], 2)
            self.assertEqual(row["entropy"]["all"]["tail_entropy"], 4.)
            self.assertEqual(row["actor"]["all"]["tail_ppo"], 2)
            self.assertEqual(row["actor"]["all"]["tail_positive"], 1)
            self.assertEqual(row["actor"]["all"]["tail_negative"], 1)
            self.assertEqual(row["actor"]["all"]["tail_abs_adv_share"], 2/6)
            with gzip.open(Path(tmp)/"im_end/151_actor.csv.gz") as f:
                self.assertEqual(len(f.readlines()), 3)
        for k, v in data.items():
            self.assertTrue(torch.equal(v, copy[k]))
