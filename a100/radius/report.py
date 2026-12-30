"""Fixed panel and final 20 PPO steps. Historical controls have different interventions."""
import csv
import json
import statistics
import sys
from pathlib import Path
from a100.site import ROOT, sha
from a100.compare import compare

out=Path.cwd()
train=ROOT/'runs'/sys.argv[1]
stage=Path(__file__).resolve().parents[2]
proof=json.loads((train/'completed.json').read_text())
assert proof['mode'] in ('base_radius','direction10') and proof['actual_updates']==800 and proof['fresh_adam']
assert proof['implementation']==sha(stage/'manifest.sha256')
assert json.loads((out/'evaluation.json').read_text())['checkpoint']==str(train/'checkpoints/global_step_200')
version=sha(out/'source/manifest.sha256')
result={name:compare(ROOT/'runs'/str(job),out,v2_stage=version)
        for name,job in [('S150',4110708),('Vanilla_S200',4110769),('L2_S200',4164801)]}
def final(rows,keys):
    chosen=[x for x in rows if 181<=int(x['step'])<=200]
    assert [int(x['step']) for x in chosen]==list(range(181,201))
    return {label:statistics.mean(float(x[k]) for x in chosen) for label,k in keys.items()}
def recent(folder):
    with (folder/'stability.csv').open() as f:
        return final(csv.DictReader(f),dict(reward='ppo_reward',entropy='entropy',grad='grad_norm',
            truncation='ppo_cap',length='ppo_length',dominant='ppo_dominant',acceptance='acceptance',
            unmapped_trajectories='ppo_unmapped',continued_trajectories='ppo_continued'))
with (stage/'historical.csv').open() as f:
    vanilla=final((r for r in csv.DictReader(f) if r['branch']=='DAPO'),
                  {k:k for k in ['reward','entropy','grad','truncation','length']})
result['S181_200']=dict(vanilla=vanilla,L2=recent(ROOT/'runs/4164797'),radius=recent(train))
result['projection']={k:proof[k] for k in ('mode','radius','window','threshold','strength','triggers','activated') if k in proof}
if proof['mode']=='direction10':
    table=result['S181_200']
    table['direction10']=table.pop('radius')
    if (stage/'EARLY175').exists():
        assert proof['radius_early_stop']['train']==train.name
        result['radius_status']='Stopped at S175. S200 evaluation skipped.'
    else:
        result['Radius_S200']=compare(ROOT/'runs/4168622',out,v2_stage=version)
        table['radius']=recent(ROOT/'runs/4168621')
result['interpretation']='Historical comparisons only. Vanilla retained Adam state. L2 used Mask267 and dual EOS.'
report=json.dumps(result,indent=2,allow_nan=False)
(out/'effect.json').write_text(report)
print(report)
