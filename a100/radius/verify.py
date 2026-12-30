"""Independent check on the on-disk distributed model, without optimizer loading."""
import json,math,sys
from pathlib import Path
import torch
import torch.distributed.tensor
from a100.radius.project import anchor,KEYS,name,RADIUS,TOL
from a100.site import SOURCE

def check(path):
    states=[torch.load(path/'actor'/f'model_world_size_8_rank_{r}.pt',map_location='cpu',weights_only=False,mmap=True) for r in range(8)]
    parts={k:(None,tuple(states[0][name(*k)].shape),0,states[0][name(*k)].numel(),0) for k in KEYS}
    base=anchor(parts)
    e=0.
    for r,state in enumerate(states):
        for k in KEYS:
            v=state[name(*k)]
            assert v.placements==(torch.distributed.tensor.Shard(0),) and v.device_mesh.mesh.tolist()==list(range(8))
            x=v.to_local().flatten()
            assert x.dtype==torch.float32 and x.numel()*8==v.numel()
            if k[0]<0 and 'lm_head.weight' in state:assert torch.equal(state['lm_head.weight'].to_local().flatten(),x)
            ref=base[k].chunk(8)[r]
            for a,b in zip(x.split(2**21),ref.split(2**21),strict=True):
                e+=(a.double()-b).square().sum().item()
        print('rank',r,'energy so far',e,flush=True)
    if path==SOURCE or json.loads((path.parents[1]/'filter_config.json').read_text())['mode']=='base_radius':
        assert math.sqrt(e)<=RADIUS+TOL
    if path==SOURCE:assert abs(e-7.82855773)<1e-4
    else:
        t=int(path.name.split('_')[-1])
        log=path.parents[1]/'base_energy.jsonl'
        expected=next(x['all253'] for x in map(json.loads,log.open()) if x['step']==t)
        assert abs(e-expected)<1e-6
    return dict(checkpoint=str(path),energy=e,distance=math.sqrt(e))
if __name__=='__main__':
    print('RELOAD_PASS',json.dumps(check(Path(sys.argv[1]) if len(sys.argv)>1 else SOURCE)),flush=True)
