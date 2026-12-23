"""Count every generated token after the first im_end, with overlap and tail diagnostics."""
import csv,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
audit=root/'token_audit'
runs=Path('/data/h100/runs')
prev=runs/'dapo8k_s320_qwen3_1p7b_base_mask267_from300'
current=runs/'dapo8k_s400_qwen3_1p7b_base_mask267_from320'
tok=Path('/data/h100/models/Qwen3-1.7B-Base')
cfg=json.load(open(tok/'tokenizer_config.json'))
assert cfg['added_tokens_decoder']['151645']['content']=='<|im_end|>'
vocab=json.load(open(tok/'tokenizer.json'))['model']['vocab']
byte_ids=list(range(33,127))+list(range(161,173))+list(range(174,256))
inv={chr(i):i for i in byte_ids}
inv.update({chr(256+i):j for i,j in enumerate(k for k in range(256) if k not in byte_ids)})
pieces={i:bytes(inv[c] for c in w) for w,i in vocab.items()}
pieces.update({int(k):v['content'].encode() for k,v in cfg['added_tokens_decoder'].items()})
def decode(ids):return b''.join(pieces.get(i,b'') for i in ids).decode(errors='replace')
def classify(tail):
    if not tail:return 'none'
    if tail==[151643]:return 'eos_only'
    if all(t<151643 or t==151643 for t in tail) and not decode([t for t in tail if t!=151643]).strip():return 'whitespace_or_eos'
    if decode([t for t in tail if t<151643]).strip():return 'visible'
    return 'markers_or_unmapped'
def measure(x):
    ids=x['ids']
    assert decode(ids)==x['text']
    start=ids.index(151645)+1 if 151645 in ids else None
    tail=ids[start:] if start else []
    unmapped=sum(t>=151669 for t in ids)
    overlap=sum(t>=151669 for t in tail)
    return dict(q=x['q'],j=x['j'],seed=x['seed'],tokens=len(ids),first=start,im_end_count=ids.count(151645),
        post=len(tail),category=classify(tail),unmapped=unmapped,overlap=overlap,union=unmapped+len(tail)-overlap,
        capped=int(len(ids)==8192),sample=ascii(decode(tail[:36])) if tail else '')
def sources():
    for s in [150,200,250,300,320,340,360,400]:
        for mode in ('raw','masked'):
            path=(audit if mode=='raw' else audit/'masked')/f'S{s}.jsonl'
            if path.exists():yield 'original',s,mode,path
    for s,folder in [(320,prev),(400,current)]:
        for mode in ('raw','masked'):
            path=folder/'evaluation'/f'{mode}.jsonl'
            if path.exists():yield 'intervention',s,mode,path
def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
out=[];detail=[]
for branch,s,mode,path in sources():
    rs=list(map(json.loads,open(path)))
    assert len(rs)==96 and {(r['q'],r['j']) for r in rs}=={(i,j) for i in range(24) for j in range(4)}
    for kind in ['sample','greedy']:
        key=dict(branch=branch,step=s,mask=mode,mode=kind)
        group=[measure(x) for x in rs if bool(x['j'])==(kind=='sample')]
        detail.extend(dict(**key,**r) for r in group)
        total={k:sum(r[k] for r in group) for k in ['tokens','post','unmapped','overlap','union']}
        post=[r for r in group if r['post']]
        out.append(dict(**key,n=len(group),im_end=sum(bool(r['first']) for r in group),post_n=len(post),
            post_cap=sum(r['capped'] for r in post),**total,post_share=total['post']/total['tokens'],union_share=total['union']/total['tokens'],
            **{c:sum(r['category']==c for r in post) for c in ['visible','eos_only','whitespace_or_eos','markers_or_unmapped']}))
if not out:raise SystemExit('No offline response JSONL files found')
write(Path(__file__).with_name('im_end_summary.csv'),out)
write(Path(__file__).with_name('im_end_responses.csv'),detail)
