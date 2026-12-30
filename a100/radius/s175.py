"""One-time gate for the radius347 run. Called on compute nodes."""
import csv
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

def increasing(xs):
    # Three positive transitions plus a net rise and a higher late mean.
    return (sum(b>a for a,b in zip(xs,xs[1:]))>=3 and xs[-1]>xs[0]
            and mean(xs[-2:])>mean(xs[:3]))

def decide(rows,windows):
    assert [int(r['step']) for r in rows]==list(range(171,176))
    assert [int(r['adam_step']) for r in rows]==list(range(336,401,16))
    def values(k):
        x=[float(r[k]) for r in rows]
        assert all(map(math.isfinite,x))
        return x
    cap=values('ppo_cap')
    reward=values('ppo_reward')
    rep=values('ppo_dominant')
    unmapped=values('ppo_unmapped_tokens')
    assert all(0<=x<=1 for x in cap+rep) and min(unmapped)>=0
    def window(end):
        def energy(t,width):
            v,=[w['energy']['all253'] for w in windows if w['end']==t and w['width']==width and w['start']==t-width]
            assert math.isfinite(v) and v>0
            return v
        e=energy(end,5)
        return dict(end=end,E=e,A=e/sum(energy(i,1) for i in range(end-4,end+1)))
    prev,now=map(window,[170,175])
    checks=dict(truncation=min(cap)>.20 and mean(cap[-2:])>mean(cap[:3])-.05,
                behavior=max(reward)<0 and (increasing(rep) or increasing(unmapped)),
                displacement=now['E']>=1.5*prev['E'] or now['A']>=prev['A']+.5)
    return dict(trigger=all(checks.values()),checks=checks,previous=prev,current=now,
                ppo_cap=cap,ppo_reward=reward,ppo_dominant=rep,ppo_unmapped_tokens=unmapped)

def evidence(root):
    with (root/'stability.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if 171<=int(r['step'])<=175]
    return decide(rows,list(map(json.loads,(root/'windows.jsonl').read_text().splitlines())))

def files(cp):
    actor=cp/'actor'
    paths=[cp/'data.pt',actor/'fsdp_config.json',actor/'huggingface/config.json']
    for r in range(8):
        paths.extend(actor/f'{k}_world_size_8_rank_{r}.pt' for k in ('model','optim','extra_state'))
        paths.append(actor/f'filter_state_rank_{r}.pt')
    return {str(p.relative_to(cp)):p.stat().st_size for p in paths}

def verify(root,t):
    from a100.train import verify_source
    from .verify import check
    cp=root/f'checkpoints/global_step_{t}'
    assert verify_source(cp,False)==t
    sizes=files(cp)
    for k,size in sizes.items():
        assert size>0
        if k.endswith('.pt'):
            with ZipFile(cp/k) as z:
                assert z.namelist() and z.testzip() is None,k
    result=check(cp)
    assert sizes==files(cp)
    return dict(reload=result,sizes=sizes)

def authorize(root,job):
    receipt=json.loads((root/'s175_switch.json').read_text())
    assert receipt['train']==job and receipt['radius']=='4168621'
    proof=json.loads((root/'s175_verified.json').read_text())
    cp=root/'checkpoints/global_step_175'
    assert proof['decision']['trigger'] and proof['decision']==evidence(root)
    assert proof['reload']['checkpoint']==str(cp) and proof['sizes']==files(cp)
    assert not (root/'STOP_EXPERIMENT').exists() and not (root/'completed.json').exists()
    assert (root/'checkpoints/latest_checkpointed_iteration.txt').read_text().strip()=='175'
    return receipt

if __name__=='__main__':
    from a100.site import ROOT
    root=ROOT/'runs/4168621'
    assert __debug__ and os.environ.get('DRIFT_ROOT')==str(ROOT)
    if sys.argv[1:] == ['test']:
        print('VERIFY_TEST',verify(root,165)['reload'])
    else:
        assert len(sys.argv)==1
        decision=evidence(root)
        print('DECISION',decision,flush=True)
        result=dict(decision=decision)
        if decision['trigger']:
            assert not (root/'failure.jsonl').exists()
            assert (root/'checkpoints/latest_checkpointed_iteration.txt').read_text().strip()=='175'
            updates=list(map(json.loads,(root/'updates.jsonl').read_text().splitlines()))
            assert [r['global_optimizer_update'] for r in updates]==list(range(1,401))
            assert all(not r['optimizer_step_skipped'] for r in updates)
            result.update(verify(root,175))
        out=root/('s175_verified.json' if decision['trigger'] else 's175_continue.json')
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
        tmp.replace(out)
