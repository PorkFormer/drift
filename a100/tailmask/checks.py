"""Scheduled preflight of escalation, whole-sequence exclusion and loss denominator."""
import json,tempfile
from pathlib import Path
import torch
from ladder import decide,level_at
from quality import decoder,masked
from a100.site import ROOT
tok=decoder(ROOT/'runs/4140932/checkpoints/global_step_170/actor/huggingface/tokenizer.json')
normal=list(range(64))*2
rows=[normal+[220]*256,normal+[220]*128,normal*64,normal*3]
lengths=torch.tensor(list(map(len,rows)))
valid=torch.arange(8192)[None,:]<lengths[:,None]
data=dict(responses=torch.tensor([r+[0]*(8192-len(r)) for r in rows]),
          response_mask=valid,advantages=valid.float())
for level,expected in enumerate([[128,256,8192,384],[128,128,8192,384],
                                 [0,0,8192,384],[0,0,0,384]],1):
    weights,report=masked(data,tok,[0,0,0,1],level)
    assert weights.sum(1).tolist()==expected and report['correct_broken']==0
    assert data['response_mask'].sum()==lengths.sum()==data['advantages'].sum()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for step in range(171,201):
        level=level_at(root,step)
        assert level==min(4,1+max(0,step-176)//5)
        (root/f'tail_{step}.json').write_text(json.dumps(dict(level=level,removed_nonzero=20)))
        cap=5 if step in (174,175) else 20
        generated={'all':dict(trajectories=100,dominant_suffix=cap),
                   'capped':dict(trajectories=cap,dominant_suffix=cap)}
        with (root/'im_end.jsonl').open('a') as f:
            print(json.dumps(dict(step=step,generated=generated)),file=f)
        decide(root,step)
print('LADDER_CHECKS_PASS')
