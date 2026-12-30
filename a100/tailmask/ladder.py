"""Five-step escalation using a fixed, pre-filter rollout statistic."""
import json
from pathlib import Path

START = 170
WINDOW = 5
LEVELS = ('strict_tail','early_tail','abnormal_sequence','abnormal_or_capped_sequence')

def level_at(root, step):
    previous = START + ((step-START-1)//WINDOW)*WINDOW
    if previous==START:
        return 1
    return json.loads((root/f'decision_{previous}.json').read_text())['next_level']

def rates(rows):
    # Fraction capped OR with >=512 copies of one ID in the final 1024.
    n=sum(r['all']['trajectories'] for r in rows)
    cap=sum(r['capped']['trajectories'] for r in rows)
    dominant=sum(r['all']['dominant_suffix']-r['capped']['dominant_suffix'] for r in rows)
    return dict(n=n, abnormal=(cap+dominant)/n, cap=cap/n)

def decide(root, step):
    if (step-START)%WINDOW:
        return
    raw={r['step']:r['generated'] for r in map(json.loads,(root/'im_end.jsonl').read_text().splitlines())}
    window=list(range(step-WINDOW+1,step+1))
    level=level_at(root,step)
    masks=[json.loads((root/f'tail_{i}.json').read_text()) for i in window]
    assert all(m['level']==level for m in masks)
    before=rates([raw[i] for i in window[:2]])
    after=rates([raw[i] for i in window[-2:]])
    removed=sum(m['removed_nonzero'] for m in masks)
    effective=(after['abnormal']<=.02 or
               (removed>0 and after['abnormal']<=.8*before['abnormal']
                and after['cap']<=before['cap']+.01))
    row=dict(step=step,level=level,mode=LEVELS[level-1],before=before,after=after,
             removed_nonzero=removed,passes_screen=effective,
             next_level=level if effective else min(level+1,len(LEVELS)))
    with (root/f'decision_{step}.json').open('x') as f:
        json.dump(row,f,indent=2)
    print('TAIL_DECISION',row,flush=True)

def fresh_restore(engine,path):
    """Native loader restores model and extra only. Check every optimizer is unused."""
    import torch
    import torch.distributed as dist
    from a100.runtime import config
    from a100.restore import check_extra
    cfg=config()
    start=cfg["resume_step"]
    a=engine.eh
    manager=engine.checkpoint_manager
    assert Path(path).resolve()==(Path(cfg['resume_source'])/'actor').resolve()
    assert manager.should_load_model and manager.should_load_extra and not manager.should_load_optimizer
    assert not engine.optimizer.state and a.counter()==a.updates==cfg['resume_updates']==0
    assert a.warm is None and a.reference.completed==start and a.reference.last==0
    a.local()
    a.outer=start+1
    rank,world=dist.get_rank(),dist.get_world_size()
    extra=torch.load(Path(path)/f'extra_state_world_size_{world}_rank_{rank}.pt',
                     map_location='cpu',weights_only=False)
    rng=manager.get_rng_state()
    check_extra(extra,rng,engine.lr_scheduler.state_dict())
    lrs=[float(g['lr']) for g in engine.optimizer.param_groups]
    assert engine.lr_scheduler.last_epoch==start and all(lr==1e-6 for lr in lrs)
    row=dict(rank=rank,updates=0,states=len(engine.optimizer.state),moments=False,
             optimizer_loaded=False,fp32_master=True,epoch=start,rng=sorted(rng),lr=lrs)
    receipts=[None]*world
    dist.all_gather_object(receipts,row)
    assert world==8 and all(r['rank']==i and r['states']==0 for i,r in enumerate(receipts))
    if not rank:
        (a.root/'restore_ranks.json').write_text(json.dumps(receipts,indent=2))
    a.log('restored',dict(path=str(path),step=start,updates=0,fresh_adam=True))
