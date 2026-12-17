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


def update(engine, device, skip=False):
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
    if not skip:
        engine.lr_scheduler.step()


def snapshot(engine):
    return (full(engine), engine.optimizer.state_dict(), engine.lr_scheduler.state_dict())


def compare(device):
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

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
        assert torch.cuda.device_count() == 2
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
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
