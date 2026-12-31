"""CPU regression for the patched verl request path without a running Ray cluster."""
import ast
import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import numpy as np
from vllm import SamplingParams
from transformers import AutoTokenizer
from a100.site import SOURCE

async def run():
    stage = Path(sys.argv[1])
    path = stage / "verl/verl/experimental/agent_loop/agent_loop.py"
    fn = next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.AsyncFunctionDef)
              and n.name == "generate_sequences" and n.args.args[1].arg == "batch")
    async def info(*args):
        return [None, None]
    async def collect(params, *args, **kwargs):
        params["logprobs"] = 0 if params.pop("logprobs") else None
        return SamplingParams(max_tokens=8192, **params)
    ns = dict(np=np, asyncio=asyncio, get_trajectory_info=info,
              RolloutTraceConfig=NS(get_instance=lambda: NS(max_samples_per_step_per_worker=None)))
    exec("from __future__ import annotations\n" + ast.unparse(fn), ns)
    tok = AutoTokenizer.from_pretrained(SOURCE/"actor/huggingface",local_files_only=True)
    cfg = NS(temperature=1., top_p=1., top_k=-1, calculate_log_probs=True,
             val_kwargs=NS(temperature=.8,top_p=.9,top_k=-1),agent=NS(default_agent_loop="single_turn_agent"))
    worker = NS(tokenizer=tok,rollout_config=cfg,_run_agent_loop=collect,_postprocess=lambda x,**kw:x)
    class Batch:
        def __len__(self):
            return 2
    for validation in (True,False):
        b=Batch()
        b.meta_info=dict(validate=validation)
        b.non_tensor_batch={"__do_sample__":[True,False]}
        params=await ns["generate_sequences"](worker,b)
        for p in params:
            assert p.stop_token_ids == ([] if validation else [151645])
            assert not p.ignore_eos and p.logprobs == 0 and p.max_tokens == 8192
            p.update_from_generation_config({},tok.eos_token_id)
            assert 151643 in p.all_stop_token_ids
            assert (151645 in p.all_stop_token_ids) == (not validation)
        assert [p.temperature for p in params] == ([.8,.8] if validation else [1.,0.])
    worker.tokenizer=NS(eos_token_id=151643,convert_tokens_to_ids=lambda _:0)
    try:
        await ns["generate_sequences"](worker,b)
    except ValueError as e:
        assert "unexpected DRIFT" in str(e)
    else:
        raise AssertionError("invalid marker accepted")
    print("TRAIN_STOP_PASS",stage)
if __name__=="__main__":
    asyncio.run(run())
