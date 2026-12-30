"""Use the remote Qwen intervention on DRIFT's unpadded FSDP policy path."""
import json
from pathlib import Path

import torch
from qwen_dapo.intervention.guard267 import restrict

LIMIT, WIDTH = 151669, 151936
_seen = set()


def check_path(cfg, unpadded, fused):
    enabled = cfg.get("mask267", False)
    if enabled and (not unpadded or fused):
        raise RuntimeError("mask267 needs unpadded, non-fused policy logits")
    return enabled


def apply(logits, labels, cfg):
    if logits.ndim != 2 or logits.shape != (labels.numel(), WIDTH) or not labels.numel():
        raise ValueError("wrong policy logits layout")
    phase = "actor" if logits.requires_grad else "old"
    rank = torch.distributed.get_rank()
    key = (cfg["output"], phase, rank)
    if key not in _seen and (labels.min().item() < 0 or labels.max().item() >= LIMIT):
        raise ValueError("unmapped policy label")
    restrict(logits)
    if key not in _seen:
        if not (logits[..., LIMIT:] == -10000.).all().item():
            raise RuntimeError("mask267 write failed")
        path = Path(cfg["output"]) / f"mask267_{phase}_{rank}.json"
        path.write_text(json.dumps(dict(rank=rank, phase=phase, limit=LIMIT, width=WIDTH,
                                        dtype=str(logits.dtype), rows=len(logits))))
        _seen.add(key)


def verify(root):
    for phase in ("old", "actor"):
        for rank in range(8):
            row = json.loads((root / f"mask267_{phase}_{rank}.json").read_text())
            if (row["rank"], row["phase"], row["limit"], row["width"]) != (rank, phase, LIMIT, WIDTH) or row["rows"] < 1:
                raise ValueError("invalid mask267 receipt")


def preflight():
    """Run in a separate process before Ray, using the staged verl loss kernel."""
    from transformers import AutoTokenizer
    from verl.utils import torch_functional as F
    from .site import SOURCE

    tokenizer = AutoTokenizer.from_pretrained(SOURCE / "actor/huggingface", local_files_only=True)
    if len(tokenizer) != LIMIT or set(tokenizer.get_vocab().values()) != set(range(LIMIT)):
        raise ValueError("tokenizer does not map precisely the expected prefix")
    if not F.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE:
        raise RuntimeError("expected Flash Attention cross entropy")
    torch.manual_seed(42)
    labels = torch.tensor([0, 1, 20, 42, 150000, 151643, 151645, 151668], device="cuda")
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(len(labels), WIDTH, device="cuda", dtype=dtype)
        x[:, LIMIT:] = 20.
        ref = x[:, :LIMIT].float().contiguous().requires_grad_()
        expected = ref.log_softmax(-1).gather(1, labels[:, None]).flatten()
        expected.sum().backward()
        x.requires_grad_()
        masked = restrict(x * 1.)
        entropy = F.entropy_from_logits(masked)
        torch.testing.assert_close(entropy.float(), F.entropy_from_logits(ref).float(), atol=.15, rtol=.01)
        actual = F.logprobs_from_logits(masked, labels, inplace_backward=True)
        actual.sum().backward()
        torch.testing.assert_close(actual.float(), expected, atol=.06, rtol=.005)
        torch.testing.assert_close(x.grad[:, :LIMIT].float(), ref.grad, atol=.005, rtol=.01)
        if x.grad[:, LIMIT:].count_nonzero().item():
            raise RuntimeError("unmapped logit has nonzero gradient")
        print("MASK267_KERNEL_PASS", dtype, flush=True)


if __name__ == "__main__":
    preflight()
