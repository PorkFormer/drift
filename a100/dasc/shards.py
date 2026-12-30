"""Route complete FP32 matrices to one owner, preserving FSDP padding and aliases."""
import math
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from .core import name, PROJS
from a100.site import FIRST

KEYS=[(i,p) for i in range(36) for p in PROJS]+[(-1,'EH')]
LAST=KEYS[-22:-1]


class Matrices:
    def __init__(self,model,opt):
        self.rank=dist.get_rank()
        self.world=dist.get_world_size()
        self.device=next(model.parameters()).device
        modules={id(m):n.replace('_fsdp_wrapped_module.','') for n,m in model.named_modules()}
        index={name(*k):k for k in KEYS}
        self.parts={}
        owned={id(p) for g in opt.param_groups for p in g['params']}
        for unit in FSDP.fsdp_modules(model):
            if unit._handle is None: continue
            flat=unit._handle.flat_param
            assert flat.dtype==torch.float32 and id(flat) in owned and not unit._use_orig_params
            for i,info in enumerate(flat._param_infos):
                k=index.get(modules[id(info.module)]+'.'+info.param_name)
                if k is None: continue
                sh=flat._shard_param_infos[i]
                part=(sh.intra_param_start_idx,sh.numel_in_shard,sh.offset_in_shard) if sh.in_shard else (0,0,0)
                assert k not in self.parts
                self.parts[k]=(flat,tuple(flat._shapes[i]),*part)
        assert set(self.parts)==set(KEYS)
        all_parts=[None]*self.world
        dist.all_gather_object(all_parts,{k:v[1:4] for k,v in self.parts.items()})
        for k in KEYS:
            cursor=0
            for r in all_parts:
                shape,start,n=r[k]
                assert shape==self.parts[k][1] and (not n or cursor==start)
                cursor+=n
            assert cursor==math.prod(shape)
        self.owner={k:j%self.world for j,k in enumerate(KEYS)}

    @torch.no_grad()
    def transfer(self,values=None,keys=KEYS):
        result={}
        for k in keys:
            flat,shape,start,n,off=self.parts[k]
            assert flat.data_ptr()==flat._local_shard.data_ptr() and flat.dtype==torch.float32
            owner=self.owner[k]
            size=math.prod(shape)
            if values is None and owner==self.rank:
                result[k]=torch.empty(shape,dtype=torch.float32,device='cpu')
            for a in range(0,size,2**24):
                b=min(a+2**24,size)
                x=torch.zeros(b-a,device=self.device,dtype=torch.float32)
                lo,hi=max(a,start),min(b,start+n)
                if hi>lo:
                    local=flat.view(-1)[off+lo-start:off+hi-start]
                if values is None:
                    if hi>lo: x[lo-a:hi-a].copy_(local)
                    dist.reduce(x,dst=owner)
                    if self.rank==owner: result[k].view(-1)[a:b].copy_(x)
                else:
                    if self.rank==owner: x.copy_(values[k].view(-1)[a:b])
                    dist.broadcast(x,src=owner)
                    if hi>lo: local.copy_(x[lo-a:hi-a])
        return result


def initialize(current,beta,span):
    """Use the mean step over S100..150 to initialize the unnormalized EMA."""
    path=FIRST/'checkpoints/global_step_100/actor'
    shards=[torch.load(path/f'model_world_size_8_rank_{i}.pt',weights_only=False,
                       map_location='cpu',mmap=True) for i in range(8)]
    history={}
    for k,x in current.items():
        if not (0<=k[0]<12 or k[0]>=33): continue
        parts=[s[name(*k)] for s in shards]
        assert all(p.dtype==torch.float32 and p.placements==(torch.distributed.tensor.Shard(0),)
                   and p.device_mesh.mesh.tolist()==list(range(8)) for p in parts)
        old=torch.cat([p.to_local() for p in parts])
        assert old.shape==x.shape
        history[k]=(x-old)*((1-beta**span)/((1-beta)*span))
    return history
