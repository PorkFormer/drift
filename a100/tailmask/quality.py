"""Loss-only tail exclusion for vanilla PPO, keeping the original denominator."""
import json
from collections import Counter
from pathlib import Path
from functools import lru_cache
import torch
from tokenizers import Tokenizer

@lru_cache
def decoder(path):
    return Tokenizer.from_file(str(path))


RULE = 'strict_v2'

def detect(ids, tok, level=1):
    """Require two adjacent 128-token blocks with the same failure mode."""
    assert 1 <= level <= 4
    if level == 4 and len(ids)==8192:
        return 0, 'capped'
    previous = set()
    for k in range(0, len(ids)-127, 128):
        block = ids[k:k+128]
        text = tok.decode(block)
        flags = set()
        if 4*text.count('\ufffd') >= max(1,len(text)):
            flags.add('bytes')
        if text and sum(c.isspace() for c in text) >= .95*len(text):
            flags.add('whitespace')
        top, count = Counter(block).most_common(1)[0]
        if count >= 64:
            flags.add(('dominant',top))
        # At least 80% of 113 overlapping 16-grams repeat within each block.
        if len({tuple(block[i:i+16]) for i in range(113)}) <= 22:
            flags.add('loop')
        if level>=2:
            if count>=96 or (text and text.count('\ufffd') >= .5*len(text)) or 'whitespace' in flags or 'loop' in flags:
                return k, 'single_block'
            if count>=51:
                flags.add(('dominant',top))
            if 8*text.count('\ufffd')>=max(1,len(text)):
                flags.add('bytes')
        common = previous & flags
        if common:
            reason = next((r for r in ('bytes','whitespace','loop') if r in common),'dominant')
            return k-128, reason
        previous = flags
    return len(ids), None

def boundary(ids, tok):
    return detect(ids,tok)[0]

def masked(data, tok, acc, level=1, arm=None, archive=None):
    valid = data['response_mask'].bool()
    assert torch.equal(valid, data.get('ppo_response_mask', valid).bool())
    lengths = valid.sum(1)
    positions = torch.arange(valid.shape[1], device=valid.device)[None,:]
    assert torch.equal(valid, positions < lengths[:,None]) and lengths.min()>0
    detected = [detect(ids[:n].tolist(), tok, level) for ids,n in
                zip(data['responses'].cpu(), lengths.tolist(), strict=True)]
    cuts = torch.tensor([0 if level>=3 and reason else k for k,reason in detected],device=valid.device)
    tail = valid & (positions >= cuts[:,None])
    adv = data['advantages']
    result = adv.masked_fill(tail,0)
    assert torch.equal(result[~tail],adv[~tail]) and not result[tail].any()
    hits = (cuts<lengths)
    report = dict(rule=RULE, level=level, reasons=dict(Counter(r for _,r in detected if r)), rows=len(cuts), tokens=int(valid.sum()), broken=int(hits.sum()),
                  correct_broken=sum(int(float(a)>0) for a,b in zip(acc,hits.tolist(),strict=True) if b),
                  tail_tokens=int(tail.sum()), removed_nonzero=int((tail & (adv!=0)).sum()),
                  cuts=[[i,k,n] for i,(k,n) in enumerate(zip(cuts.tolist(),lengths.tolist())) if k<n])
    if archive is not None and not arm:
        for i,((cut,reason),n) in enumerate(zip(detected,lengths.tolist(),strict=True)):
            if reason or n==8192:
                archive.write(json.dumps(dict(index=i,reason=reason,cut=cut,correct=float(acc[i]),
                    adv=float(adv[i,0]),ids=data['responses'][i,:n].tolist()))+'\n')
    if arm:
        assert level==3
        from entry import apply
        apply(data,tok,acc,detected,result,report,arm,archive)
    return result,report

def update(trainer,batch,original):
    from a100.runtime import config
    cfg = config()
    tok = decoder(Path(cfg['resume_source'])/'actor/huggingface/tokenizer.json')
    data = batch.batch
    adv = data['advantages']
    from ladder import level_at
    step = int(trainer.global_steps)
    arm=cfg.get('entry_arm')
    if arm or cfg.get("fixed_level")==2:
        import gzip
        with gzip.open(Path(cfg['output'])/f'flagged_{step}.jsonl.gz','xt',compresslevel=1) as archive:
            weights,report=masked(data,tok,batch.non_tensor_batch['acc'],3 if arm else 2,arm,archive)
    else:
        level = level_at(Path(cfg['output']),step)
        weights,report = masked(data,tok,batch.non_tensor_batch['acc'],level)
    report['step'] = step
    path = Path(cfg['output'])/f'tail_{step}.json'
    with path.open('x') as fp:
        json.dump(report,fp)
    print('TAIL_MASK', {k:v for k,v in report.items() if k not in ('cuts','windows')}, flush=True)
    try:
        data['advantages'] = weights
        return original(trainer,batch)
    finally:
        data['advantages'] = adv
