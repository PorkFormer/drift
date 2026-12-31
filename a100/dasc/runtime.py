"""Apply DASC before the scheduler advances and before weight publication."""
import json,time
from pathlib import Path
import torch
import torch.distributed as dist
from a100.runtime import config,restore,first_batch,actor_boundary,at_end,tails
from a100.adapter import Adapter
from a100.filters import Rule
from .core import PARAMS,control,name
from .shards import Matrices,LAST,initialize
from .windows import Windows


def free(root):
    path=root/'quota'
    if time.time()-path.stat().st_mtime>240: raise RuntimeError('stale quota')
    return int(path.read_text())


def attach(engine):
    return Dasc(engine) if engine.optimizer is not None else None


class Dasc(Adapter):
    def __init__(self,engine):
        super().__init__(engine.module,engine.optimizer,Rule('vanilla'),config()['output'])
        self.engine=engine
        self.routing=Matrices(engine.module,self.optimizer)
        self.monitor=None
        self.smooth=None
        self.step=150

    def before(self):
        assert self.counter()==self.updates and self.outer==self.step+1 and self.updates<16*self.outer
        if self.monitor is None:
            assert self.updates==2400
            initial=self.routing.transfer()
            self.history=initialize(initial,PARAMS['beta'],PARAMS['history_steps'])
            self.monitor=Windows(initial,self.routing.device,self.root,config()['mode'])

    def after(self):
        self.updates+=1
        assert self.counter()==self.updates
        self.log('updates',dict(step=self.outer,update=self.updates,lr=float(self.optimizer.param_groups[0]['lr'])))

    @torch.no_grad()
    def finish_actor(self):
        t=self.outer
        assert self.updates==16*t and self.step+1==t and dist.get_world_size()==8
        assert {int(s['step']) for s in self.optimizer.state.values()}=={self.updates}
        start=time.monotonic()
        current=self.routing.transfer()
        fixed,info,first,before,after=control(self.monitor.previous,current,self.history,
            self.routing.device,self.smooth,mode=config()['mode'])
        self.smooth=info['first_smoothed']
        if info['applied']:
            self.routing.transfer(fixed,LAST)
            check=self.routing.transfer(keys=LAST)
            assert check.keys()==fixed.keys() and all(torch.equal(check[k],x) for k,x in fixed.items())
            current.update(check)
        self.monitor.measure(t,current)
        matrices={name(*k):dict(before=r,after=after.get(k,r)) for k,r in {**first,**before}.items()}
        parts=[None]*8
        dist.all_gather_object(parts,matrices)
        self.log('controller_matrices',dict(step=t,matrices={k:v for p in parts for k,v in p.items()}))
        self.log('controller',dict(step=t,update=self.updates,seconds=time.monotonic()-start,**info))
        self.step=t
        self.full=t in config()['full_steps']
        self.engine.checkpoint_manager.checkpoint_save_contents=['model','extra']+(['optimizer'] if self.full else [])
        if t%10==0 and free(self.root)<(85 if self.full else 45):
            raise RuntimeError('insufficient quota before save')

    def save(self,path,step):
        assert self.step==step
        if self.full:
            dest=Path(path)/f'dasc_rank_{self.rank}.pt'
            tmp=dest.with_suffix('.partial')
            torch.save(dict(history=self.history,reference=self.smooth,step=step,updates=self.updates,
                            rank=self.rank,world=8,params=PARAMS,mode=config()['mode']),tmp)
            tmp.rename(dest)


def record(step,metrics,batch):
    from .report import live
    cfg=config()
    assert metrics['training/rollout_policy_version']==step-1
    tails.finish(cfg,step,metrics)
    live(Path(cfg['output']),step,metrics)
