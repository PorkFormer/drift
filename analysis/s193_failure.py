"""Replay DAPO group eligibility from recorded terminal rewards, no model loading."""
from pathlib import Path
import csv, gzip, json, statistics
from collections import defaultdict
root = Path(__file__).resolve().parents[1]
out = root/'a100/results_s150_s200/s193_failure'
out.mkdir(exist_ok=True,parents=True)

def save(name, rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read(f):
    return [json.loads(line) for line in f.read_text().splitlines()]

def stats(rows):
    groups=defaultdict(list)
    lens=[]; correct=0; marker=0; hit=0; early=0; eos=0
    for r in rows:
        n=int(r['length'])
        score=float(r['reward'])+max(n-6554,0)/1638
        assert abs(abs(score)-1)<1e-5
        ok=score>0
        groups[r['trajectory'].rsplit(':',1)[0]].append(ok)
        lens.append(n)
        correct+=ok
        m=int(r['markers'])>0
        marker+=m
        hit+=m and ok
        early+=m and n<=512
        eos+=r['terminal_eos']=='True'
    assert all(len(v)==8 for v in groups.values())
    good=sum(all(v) for v in groups.values())
    bad=sum(not any(v) for v in groups.values())
    mixed=len(groups)-good-bad
    return dict(n=len(rows),groups=len(groups),all_wrong=bad,all_right=good,eligible=mixed,
                eligible_rate=mixed/len(groups),correct=correct,accuracy=correct/len(rows),
                marker=marker,marker_rate=marker/len(rows),marker_correct=hit,marker_by512=early,
                eos=eos,avg_length=statistics.mean(lens),median=statistics.median(lens),
                capped=lens.count(8192),tail=sum(int(r['tail']) for r in rows),
                unmapped=sum(int(r['unmapped']) for r in rows))

def load(path):
    with gzip.open(path,'rt') as f:
        return list(csv.DictReader(f))

steps=[]; batches=[]; retained=[]; history=[]
for job in ('4137296','4132943','4112496','4128562'):
    d=root/'runs'/job
    metrics={r['step']:r['data'] for r in read(d/'metrics.jsonl') if r['step']>150 and 'response_length/mean' in r['data']}
    for t,m in metrics.items():
        history.append(dict(job=job,step=t,batches=m.get('train/num_gen_batches'),accept=m.get('train/dynamic_sampling_accept_rate'),
             length=m['response_length/mean'],entropy=m['actor/entropy'],reward=m['critic/rewards/mean'],
             cap=m['response_length/clip_ratio'],math=m.get('val-core/math_dapo/acc/mean@1')))
    if not (d/'im_end').is_dir():continue
    for t in range(151,194 if job=='4137296' else 201):
        base=dict(job=job,step=t,policy=t-1)
        rows=[]
        for k in range(1,11):
            p=d/f'im_end/{t}_candidate_{k}.csv.gz'
            if not p.exists():break
            batch=load(p)
            assert len(batch)==2048
            batches.append(dict(**base,batch=k,**stats(batch)))
            rows.extend(batch)
        s=stats(rows)
        if t in metrics:
            m=metrics[t]
            assert len(rows)==m['train/generated_trajectories']
            assert s['eligible']==m['train/generated_prompt_groups']-m['train/filtered_prompt_groups'],(t,s)
            a=stats(load(d/f'im_end/{t}_actor.csv.gz'))
            assert a['eligible']==256
            retained.append(dict(**base,**a))
        else:
            assert t==193 and len(rows)==20480 and s['eligible']<256
        steps.append(dict(**base,**s))
        if t in (165,170,180,190,192,193):print(base,s,flush=True)
for name,rows in [('steps',steps),('batches',batches),('actor',retained),('history',history)]:
    save(name+'.csv',rows)
print('GROUP_REPLAY_PASS',len(steps),len(batches),len(retained))
