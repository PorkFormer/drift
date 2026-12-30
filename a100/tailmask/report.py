"""Paired fixed-panel assessment with the original unmodified generation protocol."""
import json,sys
from pathlib import Path
import numpy as np
from a100.compare import compare
from a100.site import ROOT
from quality import detect,decoder

out=Path.cwd()
train=ROOT/'runs'/sys.argv[1]
proof=json.loads((train/'completed.json').read_text())
fixed=proof.get('fixed_level')==2
assert proof['actual_updates']==(800 if fixed else 480) and proof['tail_mask']
if fixed:
    assert proof['resume_step']==150 and proof['fresh_adam'] and proof['resume_updates']==0
else:
    assert proof['removed_nonzero']>0
assert json.loads((out/'evaluation.json').read_text())['checkpoint']==str(train/'checkpoints/global_step_200')
tok=decoder(train/'checkpoints/global_step_200/actor/huggingface/tokenizer.json')

def broken(folder):
    groups={'MATH128':[], 'AIME60':[]}
    for p in json.loads((folder/'panel.json').read_text()):
        flags=[]
        for seed in p['seeds']:
            name=f"{p['question_id']}_{seed}.json"
            ids=json.loads((folder/'generations/checkpoint'/name).read_text())['token_ids']
            flags.append(detect(ids,tok,2 if fixed else 1)[0]<len(ids))
        groups['MATH128' if p['dataset']=='MATH500' else 'AIME60'].append(np.mean(flags))
    return groups

new=broken(out)
result={}
for name,job in [('start',4110708 if fixed else 4146663),('control',4146665)]:
    base=ROOT/'runs'/str(job)
    result[name]=r=compare(base,out,v2_stage=proof['implementation'])
    old=broken(base)
    rng=np.random.default_rng(42)
    for panel,v in new.items():
        delta=np.array(v)-old[panel]
        draws=rng.integers(0,len(v),size=(10000,len(v)))
        r[panel]['broken']=dict(baseline=np.mean(old[panel]),treatment=np.mean(v),
            delta=delta.mean(),paired_95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())
report=json.dumps(result,indent=2,allow_nan=False)
(out/'effect.json').write_text(report)
print(report)
