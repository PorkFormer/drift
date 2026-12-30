"""Uneven shards, aliases, unchanged moments and reload on a small CPU FSDP actor."""
import io
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from a100.radius.project import project, energies, Matrices, KEYS

def test():
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    k = (0,'q')
    ref = torch.tensor([1., 2., -1., 3., -4., 0., 1.])
    shard = lambda x: x.tensor_split(dist.get_world_size())[rank].clone()
    for amplitude in (0., .1, 1., 2.):
        dx = torch.tensor([1.,-2.,0.,1.,0.,2.,-1.])*amplitude
        x = shard(ref+dx)
        stats = project({k:x},{k:shard(ref).bfloat16()},{k:shard(ref)},1.)
        expected = ref.double()+dx.double()/max(1.,dx.double().norm().item())
        torch.testing.assert_close(x,shard(expected.float()),rtol=0,atol=1e-7)
        assert stats['projected']==(dx.norm()>1).item()
        if not stats['projected']: assert torch.equal(x,shard(ref+dx))
        buf=io.BytesIO()
        torch.save(x,buf)
        buf.seek(0)
        assert energies({k:torch.load(buf,weights_only=True)},{k:shard(ref)})['all253']<=1.000001
    model=nn.Module()
    model.model=nn.Module()
    model.model.embed_tokens=nn.Embedding(8,4)
    model.lm_head=nn.Linear(4,8,bias=False)
    model.lm_head.weight=model.model.embed_tokens.weight
    model.model.layers=nn.ModuleList()
    for i in range(36):
        layer=nn.Module()
        model.model.layers.append(layer)
        layer.self_attn,layer.mlp=nn.Module(),nn.Module()
        for p in ['q','k','v','o','gate','up','down']:
            setattr(layer.self_attn if len(p)==1 else layer.mlp,p+'_proj',nn.Linear(4,4,bias=False))
    wrapped=FSDP(model,device_id=torch.device('cpu'),use_orig_params=False)
    opt=torch.optim.AdamW(wrapped.parameters(),lr=.01)
    parts=Matrices(wrapped,opt).parts
    xs={k:f.detach().narrow(0,o,n) for k,(f,_,_,n,o) in parts.items() if n}
    base={k:x.clone() for k,x in xs.items()}
    for param in wrapped.parameters():param.grad=torch.ones_like(param)
    opt.step()
    moments=[s['exp_avg'].clone() for s in opt.state.values()]
    info=project(xs,base,base,.05)
    assert info['projected'] and abs(info['radius_after']-.05)<1e-6
    assert all(torch.equal(m,s['exp_avg']) for m,s in zip(moments,opt.state.values()))
    old={k:x.clone() for k,x in xs.items()}
    for k,x in xs.items():x.copy_(base[k])
    assert not project(xs,base,old,.05)['projected']
    if rank==0:print('RADIUS_TEST_PASS',len(KEYS),info,flush=True)
    dist.destroy_process_group()
if __name__=='__main__':test()
