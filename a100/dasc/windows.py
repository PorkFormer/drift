"""Actual post-control endpoint windows. No EMA in these measurements."""
import json
import torch
import torch.distributed as dist
from .core import stats,direction,name
from .shards import KEYS


class Windows:
    def __init__(self,initial,device,root,branch="dasc"):
        self.branch=branch
        self.anchors={150:initial}
        self.previous=initial
        self.device=device
        self.root=root
        self.last={}
        self.recent={150:initial}
        self.energies={}

    def measure(self,t,current):
        self.recent[t]=current
        if t%10==0: self.anchors[t]=current
        rows=[]
        for w in [1,10,20,30,50]:
            store=self.recent if w==1 else self.anchors
            if t not in store or t-w not in store: continue
            for k,x in current.items():
                d=x.to(self.device)-store[t-w][k].to(self.device)
                r,u,v=stats(d)
                r.update(branch=self.branch,step=t,width=w,layer=k[0],proj=k[1],key=name(*k),fro=r['energy']**.5)
                self.energies[t,w,k]=r['energy']
                prev=self.last.pop((t-w,w,k),None)
                if prev is not None:
                    old=store[t-w][k]-store[t-2*w][k]
                    r.update(direction((prev[0],old,*prev[1:]),d,r,u,v))
                    del old
                if t+w<=200:
                    self.last[t,w,k]=(r,u.cpu(),v.cpu())
                rows.append(r)
                del u,v,d
                for m in (3,5):
                    if t-m*w not in store: continue
                    den=m*sum(self.energies[t-j*w,w,k] for j in range(m))
                    num=0.
                    for a,b in zip(x.split(4096),store[t-m*w][k].split(4096)):
                        num+=(a.to(self.device)-b.to(self.device)).double().square().sum().item()
                    r[f'K{m}']=num/den
        self.recent.pop(t-5,None)
        self.previous=current
        gathered=[None]*dist.get_world_size()
        dist.all_gather_object(gathered,rows)
        if not dist.get_rank():
            records=[r for part in gathered for r in part]
            assert sum(r['width']==1 for r in records)==len(KEYS)
            with (self.root/f'windows_{t}.json').open('x') as f:
                json.dump(records,f,allow_nan=False)
