"""Frozen data, verifier and request-seed contract of the offline evaluator."""

import hashlib
import json
from pathlib import Path


def lock():
    return json.loads(Path(__file__).with_name("protocol.lock.json").read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed(prompt_id, rollout):
    payload = f"offline-answer-timing-v1\0{42}\0{prompt_id}\0{rollout}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little") & 0x7FFFFFFF


def sampling(horizon, sample_seed):
    return dict(
        n=1,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        repetition_penalty=1.0,
        max_tokens=horizon,
        ignore_eos=False,
        seed=sample_seed,
    )


def verifier():
    import math_dapo

    if sha(Path(math_dapo.__file__)) != lock()["verifier_sha256"]:
        raise RuntimeError("Verifier checksum mismatch")
    return math_dapo.compute_score
