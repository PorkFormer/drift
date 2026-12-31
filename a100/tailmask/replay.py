"""CPU-only replay, with no generation or updates."""
import json, sys, torch
from pathlib import Path
from collections import Counter
from quality import decoder, masked, detect, boundary
root=Path.cwd()/'runs'
tok=decoder(root/'4140932/checkpoints/global_step_170/actor/huggingface/tokenizer.json')
def original(ids):
    prev=False
    for k in range(0,len(ids)-127,128):
        s=tok.decode(ids[k:k+128])
        bad=4*s.count('\ufffd')>=max(1,len(s))
        if prev and bad:
            return k-128
        prev=bad
    return len(ids)
assert boundary([220]*255,tok)==255
assert boundary(list(range(64))*2+[220]*256,tok)==128
assert boundary(list(range(64))*2*3,tok)==384
assert boundary(list(range(8))*32,tok)==0
assert boundary([122]*256,tok)==0
assert boundary([220]*128+list(range(64))*2+[220]*128,tok)==384
assert detect(sum(([21,i+1000] for i in range(128)),[]),tok)==(0,'dominant')
summary={}
for job in ['4146663','4146665']:
    folder=root/job
    counts=Counter()
    for q in json.loads((folder/'panel.json').read_text()):
        for seed in q['seeds']:
            f=folder/'generations/checkpoint'/f"{q['question_id']}_{seed}.json"
            row=json.loads(f.read_text())
            ids=row['token_ids']
            cut,reason=detect(ids,tok)
            old=original(ids)
            assert cut<=old
            counts.update(rows=1,correct=int(row['correct']),cap=int(row['cap']),
                          old=int(old<len(ids)),old_cap=int(old<len(ids) and row['cap']),
                          hit=int(bool(reason)),hit_cap=int(bool(reason and row['cap'])),
                          hit_correct=int(bool(reason and row['correct'])))
            if reason:
                counts[reason]+=1
    assert counts['rows']==752
    summary[job]=dict(counts)
    print(job,counts,flush=True)
data=torch.load(root/'4147534/batch.pt',map_location='cpu',weights_only=False)
_,report=masked(data,tok,data['acc'])
del report['cuts']
report['correct']=sum(int(float(a)>0) for a in data['acc'])
summary['4147534']=report
print(report,flush=True)
Path(sys.argv[1]).write_text(json.dumps(summary,indent=2))
