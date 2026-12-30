"""CPU collectives and the complete 50-step sliding history, no training."""
import torch
import torch.distributed as dist
from unittest.mock import patch
from .direction import DirectionAdapter,Adapter,constrain

def run():
    dist.init_process_group('gloo')
    rank=dist.get_rank()
    def shard(x):return x.tensor_split(dist.get_world_size())[rank].clone()
    k=(0,'q')
    zero=torch.zeros(7)
    axis=zero.clone()
    axis[0]=1
    axis[-1]=2
    perp=zero.clone()
    perp[3]=1
    for u,ss,trigger in [(axis+perp,45,True),(-axis,45,False),(perp,45,False),(axis,300,False)]:
        h=axis*9
        x=shard(h+u)
        r=constrain({k:x},{k:shard(h)},{k:shard(zero)},ss)
        assert r['projected']==trigger
        torch.testing.assert_close(x,shard(h+u-(.5*axis if trigger else zero)))
    # ||h+u||² = 39. Test both sides of the strict 39/20 boundary.
    h=torch.tensor([5.,1.,1.,1.,0.,0.,0.])
    u=torch.tensor([1.,0.,0.,0.,0.,0.,0.])
    for ss,trigger in [(19.1,False),(19.,False),(18.9,True)]:
        x=shard(h+u)
        r=constrain({k:x},{k:shard(h)},{k:shard(zero)},ss)
        assert r['projected']==trigger
        assert abs(r['A_before']-39/(ss+1))<1e-12
        torch.testing.assert_close(x,shard(h+u-(2.5/28*h if trigger else zero)))
    if rank==0:print('THRESHOLD_PASS',flush=True)
    a=DirectionAdapter.__new__(DirectionAdapter)
    a.reference=None
    a.base={k:shard(zero)}
    a.snapshots={150:{k:shard(zero)}}
    a.history={}
    a.updates=0
    a.counter=lambda:a.updates+1
    receipts=[]
    a.log=lambda name,row:receipts.append(row) if name=='direction' else None
    x=shard(zero)
    a.views=lambda:{k:x}
    def observe(self):
        self.updates+=1
        return {'filter_triggered':False}
    with patch.object(Adapter,'after',observe):
        for t in range(151,201):
            a.outer=t
            a.old={k:x.clone()}
            a.updates+=15
            x=x+shard(axis)
            a.after()
            a.finish_actor()
            assert abs(a.history[t,1]['all253']-receipts[-1]['actual_energy'])<1e-8
            if t>=160 and t%5==0:
                ratio=a.history[t,10]['all253']/sum(a.history[i,1]['all253'] for i in range(t-9,t+1))
                assert abs(ratio-receipts[-1]['A_after'])<1e-9
    assert len(receipts)==50 and sum(r['projected'] for r in receipts)==41
    assert receipts[9]['A_before']==10.0
    if rank==0:print('DIRECTION_PASS',receipts[9],receipts[-1])
    dist.destroy_process_group()
if __name__=='__main__':run()
