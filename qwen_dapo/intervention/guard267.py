"""Restrict the policy support at S300, preserving the existing fused CE layout."""
import json, os, time
from pathlib import Path
import torch

seen=set()
def audit(phase,**fields):
    if phase in seen:
        return
    seen.add(phase)
    line=json.dumps(dict(time=time.time(),pid=os.getpid(),phase=phase,**fields))+'\n'
    with open(Path(os.environ['MASK267_OUT'])/'policy_audit.jsonl','a') as f:
        f.write(line)

def restrict(logits):
    assert logits.shape[-1]==151936 and logits.dtype in (torch.bfloat16,torch.float32,torch.float16)
    # Finite floor avoids 0 * -inf in entropy. Its probability and CE gradient
    # underflow to zero. Logits here are transient, after temperature scaling.
    with torch.no_grad():
        logits[...,151669:].fill_(-10000.)
    return logits

def train_mask(logits, labels):
    phase='actor' if logits.requires_grad else 'old'
    if phase not in seen:
        assert labels.min().item()>=0 and labels.max().item()<151669
        audit(phase,rank=torch.distributed.get_rank(),shape=list(logits.shape),dtype=str(logits.dtype))
    restrict(logits)

def response_stats(batch,step,group):
    ids=batch.batch['responses']
    valid=batch.batch['response_mask'].bool()
    lengths=valid.sum(-1)
    nbad=int(((ids>=151669)&valid).sum().item())
    result=dict(step=int(step),group=group,n=len(ids),tokens=int(lengths.sum().item()),unmapped=nbad,
        clipped=int((lengths==8192).sum().item()),
        special=int(((ids>=151644)&(ids<=151656)&valid).any(-1).sum().item()))
    with open(Path(os.environ['MASK267_OUT'])/'responses.jsonl','a') as f:
        f.write(json.dumps(result)+'\n')
    if nbad:raise RuntimeError(f'Unmapped output: {result}')
    return result
