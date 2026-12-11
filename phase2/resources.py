"""Measure process-local CUDA allocator peaks and elapsed time per stage."""

import json
import os
import socket
import time
from contextlib import contextmanager

import torch


@contextmanager
def measure(stage):
    from .settings import output

    here = output / "resources"
    here.mkdir(exist_ok=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    ok = False
    try:
        yield
        torch.cuda.synchronize()
        ok = True
    finally:
        job = os.environ.get("SLURM_JOB_ID", "local")
        r = dict(
            stage=stage,
            job=job,
            node=socket.gethostname(),
            seconds=time.monotonic() - start,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            gpu=torch.cuda.get_device_name(),
            success=ok,
        )
        (here / f"{stage}-{job}-{os.getpid()}.json").write_text(json.dumps(r))
