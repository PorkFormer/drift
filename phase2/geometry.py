"""Full-vocabulary fixed-prefix functional geometry, with streamed token chunks."""

import csv
import json
from contextlib import ExitStack
from itertools import product

import torch
from common import tensors
from transformers import AutoModelForCausalLM, AutoTokenizer

from .resources import measure
from .settings import checkpoints as paths
from .settings import output as here

records = json.loads((here / "pilot/fixed.json").read_text())
assert len(records) == 64
tok = AutoTokenizer.from_pretrained(paths[150])


def model():
    return AutoModelForCausalLM.from_pretrained(
        paths[150], dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()


ref = model()
mix = model()


def metrics(hidden, weight):
    logits = torch.nn.functional.linear(hidden.float(), weight.float())
    return logits.log_softmax(-1)


def reasoning_end(ids):
    # Count only tokens preceding the final verifier answer marker. Exclude the
    # token that first overlaps the marker, including fused whitespace tokens.
    text = tok.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    offset = text.rfind(r"\boxed{")
    if offset < 0:
        return 0
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        prefix = tok.decode(
            ids[:mid], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if len(prefix) <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo


def saves(name, rows):
    with (here / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def run():
    rows = []
    terms = []
    points = set(product([0.0, 0.5, 1.0], repeat=2)) | set(
        product([0.25, 0.75], repeat=2)
    )
    bounds = {
        (r["question"], r["seed"]): reasoning_end(r["ids"][r["prompt_length"] :])
        for r in records
        if r["correct"]
    }
    for alpha, beta in sorted(points):
        with ExitStack() as stack:
            a = tensors(paths[150], stack)
            b = tensors(paths[300], stack)
            assert a.keys() == b.keys()
            for name, p in mix.named_parameters():
                weight = alpha if name == "model.embed_tokens.weight" else beta
                p.copy_(
                    torch.lerp(
                        a[name].get_tensor(name).float(),
                        b[name].get_tensor(name).float(),
                        weight,
                    )
                )
        for r in records:
            ids = torch.tensor(r["ids"], device="cuda")[None, :]
            offset = r["prompt_length"] - 1
            h0 = ref.model(ids, use_cache=False).last_hidden_state[0, offset:-1]
            h = mix.model(ids, use_cache=False).last_hidden_state[0, offset:-1]
            targets = ids[0, offset + 1 :]
            nll = kl = eos = entropy = 0.0
            valid = 0
            for i in range(0, len(targets), 64):
                sl = slice(i, i + 64)
                p = metrics(h0[sl], ref.lm_head.weight)
                q = metrics(h[sl], mix.lm_head.weight)
                y = targets[sl]
                mask = ~torch.isin(y, torch.tensor(tok.all_special_ids, device="cuda"))
                if r["correct"]:
                    mask &= (
                        torch.arange(i, i + len(y), device="cuda")
                        < bounds[r["question"], r["seed"]]
                    )
                    nll -= (
                        q.gather(1, y[:, None]).squeeze(1)[mask].double().sum().item()
                    )
                    valid += int(mask.sum())
                kl += (p.exp() * (p - q)).double().sum().item()
                eos += q[:, tok.eos_token_id].exp().double().sum().item()
                entropy -= (q.exp() * q).double().sum().item()
            rows.append(
                dict(
                    alpha=alpha,
                    beta=beta,
                    question=r["question"],
                    seed=r["seed"],
                    tokens=len(targets),
                    nll_tokens=valid,
                    nll_sum=nll,
                    kl_sum=kl,
                    eos_sum=eos,
                    entropy_sum=entropy,
                )
            )
            if (alpha, beta) == (0.0, 1.0):
                with ExitStack() as stack:
                    b = tensors(paths[300], stack)["model.embed_tokens.weight"]
                    w1 = (
                        b.get_tensor("model.embed_tokens.weight")
                        .to("cuda", torch.bfloat16)
                        .float()
                    )
                w0 = ref.lm_head.weight.float()
                dw = w1 - w0
                gram = torch.zeros((3, 3), dtype=torch.float64, device="cuda")
                resid = 0.0
                for i in range(0, len(targets), 32):
                    x = h0[i : i + 32].float()
                    y = h[i : i + 32].float()
                    dh = y - x
                    v = torch.stack([x @ dw.T, dh @ w0.T, dh @ dw.T])
                    resid = max(
                        resid, (y @ w1.T - x @ w0.T - v.sum(0)).abs().max().item()
                    )
                    v = v.double().flatten(1)
                    gram += v @ v.T
                terms.append(
                    dict(
                        question=r["question"],
                        seed=r["seed"],
                        tokens=len(targets),
                        gram=gram.tolist(),
                        max_residual=resid,
                    )
                )
                del w0, w1, dw
        saves("geometry_tokens.csv", rows)
    (here / "logits_gram.json").write_text(json.dumps(terms))
    assert len(terms) == 64


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    with measure("geometry"):
        run()
