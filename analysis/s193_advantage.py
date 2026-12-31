"""Check group reward sign and actual PPO exposure of terminal-marker trajectories."""
import csv, gzip, math, statistics
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root/'a100/results_s150_s200/s193_failure'
steps=[]
for t in range(151,193):
    groups=defaultdict(list)
    with gzip.open(root/f'runs/4137296/im_end/{t}_actor.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            groups[r['trajectory'].rsplit(':',1)[0]].append(r)
    assert len(groups)==256
    vals=[]
    positive_wrong=0; reversed_by_length=0
    for rows in groups.values():
        assert len(rows)==8
        rw=[float(r['reward']) for r in rows]
        mean=statistics.mean(rw)
        raw=[v+max(int(r["length"])-6554,0)/1638 for r,v in zip(rows,rw)]
        assert all(abs(abs(v)-1)<1e-5 for v in raw)
        std=statistics.stdev(rw)
        for r,v,score in zip(rows,rw,raw):
            ppo=int(r['ppo'])
            n=int(r['length'])
            marker=int(r['markers'])
            assert not int(r['tail']) and marker<=1
            adv=(v-mean)/(std+1e-6)
            if marker and adv>0 and score<0:
                positive_wrong+=1
                reversed_by_length+=int(score<statistics.mean(raw))
            weight=float(r['abs_adv'])
            assert math.isclose(abs(adv)*ppo,weight,abs_tol=.025,rel_tol=1e-4),(t,adv,ppo,weight)
            vals.append((marker,adv,ppo,weight,ppo==n))
    marked=[v for v in vals if v[0]]
    steps.append(dict(step=t,marked=len(marked),positive=sum(v[1]>0 for v in marked),
        negative=sum(v[1]<0 for v in marked),full_mask=sum(v[4] for v in marked),
        positive_wrong=positive_wrong,reversed_by_length=reversed_by_length,
        ppo_token_share=sum(v[2] for v in marked)/sum(v[2] for v in vals),
        abs_adv_share=sum(v[3] for v in marked)/sum(v[3] for v in vals),
        terminal_abs_adv_share_lower_bound=sum(abs(v[1]) for v in marked if v[4])/sum(v[3] for v in vals)))
with (out/'advantage.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=steps[0],lineterminator='\n')
    w.writeheader()
    w.writerows(steps)
print('ADV_REPLAY_PASS',len(steps),steps[-1])
