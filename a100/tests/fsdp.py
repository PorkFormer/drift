"""2-rank exercise of the patched engine with real weight tying, AdamW and checkpoint I/O."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from transformers import PretrainedConfig

from a100.adapter import Adapter
from a100.filters import Rule

from . import update_filters_reference as oracle

CKPT = Path.cwd() / "global_step_1"
SHAPE = (31, 8)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.embed_tokens = nn.Embedding(*SHAPE)
        self.lm_head = nn.Linear(SHAPE[1], SHAPE[0], bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        # An unrelated trainable tail and padding force a non-row-aligned split.
        self.backbone = nn.Linear(5, 1, bias=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def can_generate(self):
        return False

    def forward(self, x):
        return self.lm_head(x).T, self.backbone.weight.sum()


def make(device, rule):
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager

    torch.manual_seed(112)
    net = FSDP(
        Toy().to(device),
        device_id=device,
        use_orig_params=False,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.97**step)
    adapter = Adapter(net, opt, rule, Path.cwd()) if rule else None
    return SimpleNamespace(
        module=net,
        optimizer=opt,
        lr_scheduler=schedule,
        eh=adapter,
        optimizer_config=SimpleNamespace(clip_grad=1.0),
        _qat_enabled=False,
        scaler=None,
        _is_offload_param=False,
        _is_offload_optimizer=False,
        checkpoint_manager=FSDPCheckpointManager(net, opt, schedule),
    )


def full(engine):
    with FSDP.summon_full_params(engine.module, writeback=False):
        model = engine.module.module
        assert model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
        return (
            model.embed_tokens.weight.detach().cpu().clone(),
            model.backbone.weight.detach().cpu().clone(),
        )


def update(engine, device, skip=False, end_outer=True):
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    engine.optimizer.zero_grad()
    y, tail = engine.module(torch.eye(SHAPE[1], device=device))
    dose = torch.ones_like(y)
    loss = (y * dose).sum() + tail
    (engine.scaler.scale(loss) if engine.scaler is not None else loss).backward()
    if skip:
        next(engine.module.parameters()).grad.fill_(float("inf"))
    if engine.eh is None:
        engine.module.clip_grad_norm_(1.0)
        engine.optimizer.step()
    else:
        FSDPEngine.optimizer_step(engine)
    if not skip and end_outer:
        engine.lr_scheduler.step()


def snapshot(engine):
    return (full(engine), engine.optimizer.state_dict(), engine.lr_scheduler.state_dict())


def test_ppo(device):
    from a100.ppo_spectrum import StepSpectrum, verify_steps

    for enabled in (False, True):
        engine = make(device, Rule("scalar_matched"))
        eh = engine.eh
        if enabled:
            eh.ppo = StepSpectrum(eh.layout, eh.layout.split_rows, Path.cwd(), 16, 0, 0)
        start = full(engine)[0]
        for i in range(16):
            update(engine, device, end_outer=(i == 15))
        state = snapshot(engine)
        if not enabled:
            baseline = state
            expected_warm = eh.warm
            expected_rng = torch.get_rng_state()
        else:
            torch.testing.assert_close(state, baseline, rtol=0, atol=0)
            assert torch.equal(expected_warm, eh.warm) and torch.equal(expected_rng, torch.get_rng_state())
    if not dist.get_rank():
        assert verify_steps(Path.cwd(), dict(updates_per_step=16, resume_step=0,
                            stop_step=1, resume_updates=0, shape=SHAPE)) == 1
        row = json.loads(Path("ppo_spectrum.jsonl").read_text())
        s = torch.linalg.svdvals(state[0][0].double() - start.double())
        assert abs(row["ppo_E1"] - s[0].square().item()) < 1e-12
        assert abs(row["ppo_energy"] - s.square().sum().item()) < 1e-12
        assert row["ppo_right_cosine"] is None
        print("PPO_FSDP_MATCH_SVD_AND_UNCHANGED_PASS")


def test_v2(device, reload):
    from a100 import runtime
    from a100.filters import V2
    from a100.cumulative import Reference
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    directory = Path.cwd() / "v2"
    directory.mkdir(exist_ok=True)
    ckpt = directory / "global_step_1"
    rank = dist.get_rank()
    if not reload and not rank:
        for step in (1, 2):
            (directory / f"behavior_{step}.json").write_text(json.dumps(
                dict(step=step, published=step-1, actual=step-1, updates=2*(step-1))))
    dist.barrier()
    for kind in (V2[:1] if reload else (None, V2[3], V2[1], V2[2], V2[0])):
        engine = make(device, Rule(kind) if kind else None)
        eh = engine.eh
        if eh:
            eh.root = directory
            eh.reference = Reference(directory, 2, int(reload), 2*int(reload))
        if reload:
            cfg = directory / "cfg.json"
            if not rank:
                cfg.write_text(json.dumps(dict(resume_source=str(ckpt), initial=False, resume_updates=2)))
            dist.barrier()
            os.environ["DRIFT_FILTER_CONFIG"] = str(cfg)
            runtime.config.cache_clear()
            FSDPEngine.load_checkpoint(engine, str(ckpt / "actor"), del_local_after_load=False)
            assert eh.reference.weight is None and eh.counter() == 2
        for step in range(2 if reload else 1, 3):
            start = full(engine)[0]
            for i in range(2):
                update(engine, device, end_outer=False)
                if eh:
                    assert eh.reference.index == i+1
                    if i == 0:
                        try:
                            eh.save(directory, step)
                        except ValueError:
                            pass
                        else:
                            raise AssertionError("mid-step save")
            if eh:
                FSDPEngine.lr_scheduler_step(engine)
                assert eh.reference.weight is None
            else:
                engine.lr_scheduler.step()
            if kind == V2[0] and step == 1:
                engine.checkpoint_manager.save_checkpoint(str(ckpt / "actor"), global_step=1)
                eh.save(ckpt / "actor", 1)
                dist.barrier()
            if eh and not rank:
                row = json.loads((directory / "updates.jsonl").read_text().splitlines()[-1])
                assert row["rollout_policy_version"] == step-1
            end = full(engine)[0]
            if eh and not rank:
                assert abs(row["norm_cum_actual"] - (end-start).double().norm().item()) < 1e-6
        if kind is None:
            baseline = snapshot(engine)
        elif kind == V2[3]:
            torch.testing.assert_close(snapshot(engine), baseline, rtol=0, atol=0)
        elif kind == V2[0]:
            expected = directory / f"expected-{rank}.pt"
            state = snapshot(engine), eh.warm
            if reload:
                torch.testing.assert_close(state, torch.load(expected, weights_only=True, map_location="cpu"),
                                           rtol=0, atol=0, check_device=False)
            else:
                torch.save(state, expected)
    if not rank:
        print("V2_FRESH_RESTORE_PASS" if reload else "V2_FSDP_WRITE_AND_IDENTITY_PASS")


def compare(device):
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    test_v2(device, False)
    test_ppo(device)
    base = make(device, None)
    origin, _ = full(base)
    update(base, device)
    (proposal, backbone), moments, schedule = snapshot(base)
    raw = (proposal - origin).numpy()
    spec = oracle.spectral_filter(raw)
    assert (abs(spec - raw) > 1e-5).any()
    for rule in (
        Rule("spectral_soft", enabled=False),
        Rule("spectral_soft", alpha=0),
        Rule("vanilla"),
        Rule("scalar_matched"),
        Rule("spectral_soft"),
    ):
        engine = make(device, rule)
        update(engine, device)
        (actual, other), state, lr = snapshot(engine)
        assert torch.equal(other, backbone) and lr == schedule
        torch.testing.assert_close(state, moments, rtol=0, atol=0)
        if rule.kind == "vanilla" or not rule.enabled or not rule.alpha:
            assert torch.equal(actual, proposal)
        else:
            expected = spec if rule.kind == "spectral_soft" else oracle.norm_matched_scalar(raw, spec)
            torch.testing.assert_close(
                actual - origin, torch.from_numpy(expected).float(), atol=5e-7, rtol=1e-4
            )
        assert engine.eh.updates == 1
    if device.type == "cuda":
        engine._uses_fsdp2_cpu_offload_policy = False
        engine.model_config = SimpleNamespace(lora={})
        export, _ = FSDPEngine.get_per_tensor_param(engine)
        tensors = dict(export)
        for name in ("lm_head.weight", "embed_tokens.weight"):
            assert torch.equal(tensors[name].cpu(), actual), "rollout export differs"
        if not dist.get_rank():
            print("ROLLOUT_EXPORT_PASS")
    if device.type == "cpu":
        # The upstream save wrapper always tries to move CPU weights to a GPU.
        engine.checkpoint_manager.save_checkpoint(str(CKPT / "actor"), global_step=1)
        engine.eh.save(CKPT / "actor", 1)
        dist.barrier()
    else:
        FSDPEngine.save_checkpoint(engine, str(CKPT / "actor"), global_step=1)
    warm = engine.eh.warm.clone()
    update(engine, device, skip=True)
    assert torch.equal(engine.eh.warm, warm) and engine.eh.updates == 1
    assert torch.equal(full(engine)[0], actual)
    update(engine, device)
    torch.save((snapshot(engine), engine.eh.warm), f"expected-{dist.get_rank()}.pt")
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

    scaled = make(device, Rule("spectral_soft"))
    scaled.scaler = ShardedGradScaler(device=device.type, init_scale=16.0)
    update(scaled, device, skip=True)
    assert scaled.scaler.get_scale() == 8 and scaled.eh.updates == 0 and scaled.eh.warm is None
    assert torch.equal(full(scaled)[0], origin)
    if not dist.get_rank():
        print("AMP_SKIP_PASS")
    from a100.filters import FilterFailure

    for kind in ("spectral_soft", "scalar_matched"):
        failing = make(device, Rule(kind, iterations=1))
        try:
            update(failing, device)
        except FilterFailure as exc:
            assert exc.info["status"] == "spectral_nonconvergence"
        else:
            raise AssertionError("expected treatment to stop")
        if not dist.get_rank():
            event = json.loads(Path("failure.jsonl").read_text().splitlines()[-1])
            assert event["filter_kind"] == kind and event["status"] == "spectral_nonconvergence"
            assert event["optimizer_update_before"] == 0 and event["optimizer_update_after"] == 1
            assert not event["filter_triggered"] and not event["spectral_estimation_valid"]
            print("FAIL_CLOSED_PASS", kind)
    base, inactive = make(device, None), make(device, Rule("spectral_soft", sigma_floor=100.0))
    for model in (base, inactive):
        update(model, device)
    torch.testing.assert_close(snapshot(base), snapshot(inactive), rtol=0, atol=0)
    if not dist.get_rank():
        print("FSDP_WRITE_PASS")


def reload_test(device):
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    cfg = Path.cwd() / "filter.json"
    if not dist.get_rank():
        cfg.write_text(json.dumps(dict(resume_source=str(CKPT), initial=False, resume_updates=1)))
    dist.barrier()
    os.environ["DRIFT_FILTER_CONFIG"] = str(cfg)
    engine = make(device, Rule("spectral_soft"))
    FSDPEngine.load_checkpoint(engine, str(CKPT / "actor"), del_local_after_load=False)
    assert engine.eh.updates == 1 and engine.eh.warm is not None
    restored_lr = engine.optimizer.param_groups[0]["lr"]
    update(engine, device)
    assert engine.eh.lr == restored_lr == 0.005 * 0.97
    expected = torch.load(f"expected-{dist.get_rank()}.pt", weights_only=True, map_location="cpu")
    torch.testing.assert_close(
        (snapshot(engine), engine.eh.warm), expected, check_device=False, rtol=0, atol=0
    )
    if not dist.get_rank():
        rows = [json.loads(line) for line in Path("updates.jsonl").read_text().splitlines()]
        assert rows[-1]["lr"] == restored_lr
        print("RESTORED_LR_PASS", restored_lr)
        print("FRESH_PROCESS_RESTORE_PASS")


def main():
    gpu = sys.argv[1] == "gpu"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if gpu else torch.device("cpu")
    if gpu:
        assert torch.cuda.device_count() in (2, 8)
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if gpu else "gloo")
    try:
        if not dist.get_rank():
            print(
                torch.__version__,
                dist.get_backend(),
                dist.get_world_size(),
                torch.cuda.get_device_name() if gpu else "CPU",
                flush=True,
            )
        (compare if sys.argv[2] == "write" else reload_test)(device)
        if sys.argv[2] == "reload":
            test_v2(device, True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
