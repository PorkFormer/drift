from pathlib import Path
import json,codecs,csv,re,collections
base=Path('/models/Qwen3-1.7B-Base')
vocab=json.load(open(base/'tokenizer.json'))['model']['vocab']
a=list(range(33,127))+list(range(161,173))+list(range(174,256))
inv={chr(i):i for i in a}
inv.update({chr(256+i):j for i,j in enumerate(k for k in range(256) if k not in a)})
pieces={i:bytes(inv[c] for c in w) for w,i in vocab.items()}
pieces.update({int(k):v['content'].encode() for k,v in json.load(open(base/'tokenizer_config.json'))['added_tokens_decoder'].items()})
def decode(ids):return b''.join(pieces.get(i,b'') for i in ids)
import sys,random,statistics
sys.path.insert(0,'../../../analysis')
from math_dapo import compute_score
refs=json.load(open('../code/refs.json'))
assert len(refs)==24
def score(x):
    ids=x['ids']
    assert decode(ids).decode(errors='replace')==x['text']
    txt=decode(i for i in ids if not 151643<=i<=151656).decode(errors='replace')
    v=compute_score(txt,refs[x['q']])
    assert len(ids)<=8192 and (len(ids)==8192 or ids[-1]==151643)
    return dict(length=len(ids),eos=int(ids[-1]==151643),clip=int(len(ids)==8192),correct=int(v['acc']),
        invalid=int(v['pred'] in ('','[INVALID]',None)),pred=ascii(v['pred']),
        unmapped=sum(k>=151669 for k in ids),special=int(any(151644<=i<=151656 for i in ids)),
        corrupt=int(bool(re.search('[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]',txt))),
        loop=int(len(ids)>=8 and 2*len(set(zip(*(ids[i:] for i in range(8)))))<=len(ids)-7))
def write(name,rs):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rs[0].keys())
        w.writeheader();w.writerows(rs)
def read(p):
    data={(x['q'],x['j']):x for x in map(json.loads,open(p))}
    assert len(data)==96
    return data
from statistics import mean
def evaluate(path):
    rs=read(path)
    out=[]
    for (q,j),x in sorted(rs.items()):
        assert x['step'] in (320,400) and x['seed']==42+4*q+j
        v=score(x)
        out.append(dict(q=q,j=j,mode='sample' if j else 'greedy',hit=int(v['unmapped']>0),**v))
    return out

def main():
    reference=json.load(open('../code/baselines.json'))
    allrows=[];summary=[];ci=[]
    for policy in ['raw','masked']:
        groups={'S320':reference['320_'+policy], 'S400_original':reference['400_'+policy],
                'S400_intervention':evaluate(policy+'.jsonl')}
        for group,rs in groups.items():
            for r in rs:allrows.append(dict(policy=policy,group=group,**r))
            for mode in ['sample','greedy']:
                sub=[r for r in rs if r['mode']==mode]
                total=sum(r['length'] for r in sub)
                cnt={k:sum(r[k] for r in sub) for k in 'hit unmapped special corrupt loop clip eos invalid correct'.split()}
                summary.append(dict(policy=policy,group=group,mode=mode,n=len(sub),tokens=total,mean_length=total/len(sub),
                                    unmapped_share=cnt['unmapped']/total,**cnt))
        for control in ['S320','S400_original']:
            for mode in ['sample','greedy']:
                for m in ['hit','unmapped','clip','correct','invalid','length','corrupt','special','loop']:
                    dif=[]
                    for q in range(24):
                        def avg(k):return mean(r[m] for r in groups[k] if r['q']==q and r['mode']==mode)
                        dif.append(avg('S400_intervention')-avg(control))
                    rng=random.Random(42)
                    boots=sorted(sum(rng.choices(dif,k=24))/24 for _ in range(10000))
                    ci.append(dict(policy=policy,control=control,mode=mode,metric=m,delta=mean(dif),lo=boots[249],hi=boots[9749]))
    write('scores.csv',allrows);write('summary.csv',summary);write('contrasts.csv',ci)
    from progress import compare
    compare(Path('..'))
if __name__=='__main__':main()
