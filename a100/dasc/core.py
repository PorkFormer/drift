"""Grouped DASC on whole matrices owned by disjoint ranks. No optimizer mutation."""
import math
import torch
import torch.distributed as dist
from torch.nn.functional import normalize

PARAMS = dict(beta=.95, kappa=1.8, low=.12, high=.25, max_change=.20,
              alpha_max=1., trials=5, history_steps=50, reference_smoothing=.9)
PROJS = ('q','k','v','o','gate','up','down')


def name(i,p):
    if i<0:
        return 'model.embed_tokens.weight'
    return f"model.layers.{i}.{'self_attn' if p in PROJS[:4] else 'mlp'}.{p}_proj.weight"


def stats(d):
    """FP32 deltas, shorter-side FP64 Gram, exact top-8 vectors and PR."""
    x=d.T if d.shape[0]<d.shape[1] else d
    gram=torch.zeros((x.size(1),)*2,dtype=torch.float64,device=x.device)
    for part in x.split(4096):
        z=part.double()
        gram.addmm_(z.T,z)
    e=gram.trace().item()
    if not math.isfinite(e) or e<=0:
        raise ArithmeticError('empty or nonfinite displacement')
    a,v=torch.linalg.eigh(gram)
    a=a.flip(0).clamp_min(0)
    if abs(a.sum().item()/e-1)>1e-7:
        raise ArithmeticError('Gram trace mismatch')
    p=a/e
    v=v[:,-8:].flip(1).contiguous()
    u=normalize(torch.cat([b.double()@v for b in x.split(4096)]),dim=0)
    if x.shape!=d.shape: u,v=v,u
    pr=1/p.square().sum().item()
    r=dict(energy=e,sigma1=a[0].sqrt().item(),gap=(a[0]/a[1].clamp_min(1e-100)).sqrt().item(),
           pr=pr,pr_norm=pr/min(d.shape),stable_rank=1/p[0].item(),
           effective_rank=(-torch.special.xlogy(p,p).sum()).exp().item(),
           **{f'top{k}':p[:k].sum().item() for k in (1,2,4,8,16,32)})
    return r,u,v


def direction(old,d,r,u,v):
    a,b,l,h=old
    left=l.T@u.cpu()
    right=h.T@v.cpu()
    proj=dot=0.
    for y,z,q in zip(d.split(4096),b.split(4096),l.split(4096)):
        dot+=(y*z.to(d.device)).sum(dtype=torch.double).item()
        proj+=(q[:,0].to(d.device)@(y.double()@h[:,0].to(d.device))).item()
    return dict(rank1_cos=(left[0,0]*right[0,0]).item(),left_cos=abs(left[0,0].item()),
                right_cos=abs(right[0,0].item()),fro_cos=dot/math.sqrt(a['energy']*r['energy']),
                left_overlap8=left.square().sum().item()/8,right_overlap8=right.square().sum().item()/8,
                projection_energy=proj**2/r['energy'],delta=r['top1']-a['top1'],
                log_change=math.log((r['top1']+1e-12)/(a['top1']+1e-12)))


def total(device, values):
    z=torch.tensor(values,dtype=torch.double,device=device)
    if dist.is_initialized(): dist.all_reduce(z)
    if not torch.isfinite(z).all(): raise ArithmeticError('nonfinite DASC reduction')
    return z.tolist()


def inner(x,y):
    return (x.double()*y.double()).sum().item()


def weighted(rows,device):
    e,s=total(device,[sum(r['energy'] for r in rows.values()),
                      sum(r['energy']*r['top1'] for r in rows.values())])
    if e<=0: raise ArithmeticError('missing group')
    return s/e


@torch.no_grad()
def control(previous, current, history, device, smooth=None, params=PARAMS, mode='dasc'):
    """Entries are CPU master copies keyed by (layer, projection). Return rounded weights."""
    if mode not in ('dasc','scalar'): raise ValueError(mode)
    beta=params['beta']
    first,deep,axes={},{},{}
    def candidate(k,x):
        return history[k].to(device)*beta+(x.to(device)-previous[k].to(device))
    for k in history:
        r,u,v=stats(candidate(k,current[k]))
        if k[0]<12:
            first[k]=r
        else:
            assert k[0]>=33
            deep[k]=r
            axes[k]=(u[:,0].cpu(),v[:,0].cpu())
    f=weighted(first,device)
    rho=weighted(deep,device)
    a=params['reference_smoothing']
    smooth=f if smooth is None else a*smooth+(1-a)*f
    tau=min(params['high'],max(params['low'],params['kappa']*smooth))
    alpha=params['alpha_max']*min(1.,max(0.,rho/tau-1))
    numer=denom=norm=0.
    grad={}
    for k,r in deep.items():
        l,h=axes[k]
        g=(torch.outer(l.to(device),h.to(device))*r['sigma1']).float()
        g.add_(candidate(k,current[k]),alpha=-rho)
        d=current[k].to(device)-previous[k].to(device)
        numer+=inner(d,g)
        denom+=inner(g,g)
        norm+=inner(d,d)
        grad[k]=g.cpu()
    numer,denom,norm=total(device,[numer,denom,norm])
    coeff=alpha*max(0.,numer)/max(denom,1e-30)
    coeff=min(coeff,params['max_change']*math.sqrt(norm/max(denom,1e-30)))
    accepted={}
    post=deep
    after=rho
    trial_count=0
    change=0.
    ratio=1.
    for _ in range(params['trials']):
        if not coeff: break
        trial_count+=1
        trial,rows={},{}
        err=length=0.
        for k in deep:
            x=current[k].to(device)
            new=x-coeff*grad[k].to(device)
            trial[k]=new.cpu()
            rows[k]=stats(candidate(k,new))[0]
            err+=inner(new-x,new-x)
            d=new-previous[k].to(device)
            length+=inner(d,d)
        newrho=weighted(rows,device)
        err,length=total(device,[err,length])
        if (newrho<rho and err>0 and err<=norm*params['max_change']**2 and length<=norm):
            accepted,post,after=trial,rows,newrho
            change,ratio=math.sqrt(err/norm),math.sqrt(length/norm)
            break
        coeff*=.5
    proposal=after
    if mode=='scalar' and change:
        err=0.
        for k in deep:
            old=previous[k].to(device)
            x=current[k].to(device)
            new=old+ratio*(x-old)
            accepted[k]=new.cpu()
            post[k]=stats(candidate(k,new))[0]
            err+=inner(new-x,new-x)
        after=weighted(post,device)
        change=math.sqrt(total(device,[err])[0]/norm)
    for k in history:
        history[k]=candidate(k,accepted.get(k,current[k])).cpu()
    info=dict(mode=mode,first=f,first_smoothed=smooth,threshold=tau,alpha=alpha,
              before=rho,after=after,R_before=rho/(f+1e-12),R_after=after/(f+1e-12),
              dasc_proposal=proposal,correction_ratio=change,matched_scale=ratio,
              attempted=trial_count,applied=bool(change),backtrack_rejected=bool(trial_count and not change),
              projection_numerator=numer,projection_denominator=denom,update_norm=math.sqrt(norm),
              coefficient=coeff if change else 0.)
    return accepted,info,first,deep,post
