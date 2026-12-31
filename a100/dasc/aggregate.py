"""Same estimators as analysis/dapo4_spectrum, with support for incomplete history."""
import pandas as pd
import numpy as np
from .core import PROJS as projs
eps=1e-12
def zscore(x):
    y=[]
    for j,a in enumerate(x):
        h=np.asarray(x.iloc[:j].dropna())
        if len(h)<3 or np.isnan(a):
            y.append(np.nan)
            continue
        m=np.median(h)
        y.append((a-m)/(max(1.4826*np.median(abs(h-m)),1e-7,.01*np.median(abs(h)))+eps))
    return y

def aggregate(df,d,root):
    out=root/'results'
    out.mkdir(exist_ok=True)
    def save(frame,name):
        tmp=out/(name+'.tmp')
        frame.to_csv(tmp,index=False,float_format='%.12g')
        tmp.replace(out/(name+'.csv'))
    save(d,'training')
    idx=['branch','width','step']
    past=df[idx+['key','top1']].copy()
    past.step+=past.width
    df=df.merge(past.rename(columns={'top1':'previous'}),how='left',on=idx+['key'],validate='1:1')
    df['delta']=df.top1-df.previous
    df['log_change']=np.log((df.top1+eps)/(df.previous+eps))
    df['Z']=df.groupby(['branch','width','key']).delta.transform(zscore)
    save(df,'matrices')
    rows=[]
    joint=[]
    for (b,w,t),g in df.groupby(idx):
        l=g.layer
        at=g.proj.isin(projs[:4])
        masks=dict(First=l.between(0,11),Middle=l.between(12,23),Late=l>=24,Last3=l>=33,All=l>=0,EH=l==-1,
                   Attention=at,MLP=(~at)&(l>=0),Last3Attn=at&(l>=33),Last3MLP=(~at)&(l>=33))
        masks.update({p:g.proj==p for p in projs})
        masks.update({f'L{i:02}':l==i for i in range(36)})
        point=dict(branch=b,width=w,step=t)
        stats={}
        for name,mask in masks.items():
            x=g[mask]
            q=x.top1.to_numpy()
            pr=x.pr.to_numpy()
            r=dict(**point,group=name,n=len(x),energy=x.energy.sum(),top1=np.average(q,weights=x.energy),top1_mean=q.mean(),
                   top1_median=np.median(q),top1_p90=np.quantile(q,.9),top1_max=q.max(),pr=np.median(pr),pr_mean=pr.mean(),
                   pr_weighted=np.average(pr,weights=x.energy),pr_p10=np.quantile(pr,.1),pr_p90=np.quantile(pr,.9),
                   pr_norm=x.pr_norm.median(),gap=x.gap.median())
            if x.delta.notna().all():
                r.update(up=(x.delta>0).sum(),sync=(x.delta>0).mean(),M=x.delta.median(),Mplus=x.delta.clip(lower=0).mean(),P=x.log_change.median())
                for z in (2,3,4):
                    if x.Z.notna().all():
                        high=(x.Z>z)&(x.delta>0)
                        r[f'count{z}']=high.sum()
                        r[f'sig{z}']=high.mean()
            for k in 'rank1_cos left_cos right_cos fro_cos left_overlap8 right_overlap8 projection_energy K3 K5'.split():
                if x[k].notna().all(): r[k]=x[k].median()
            stats[name]=r
            rows.append(r)
        a,m,h,s=[stats[k]['top1'] for k in ('First','Middle','Late','Last3')]
        rr=s/(a+eps)
        r={**stats['Last3'],**{k:stats[k]['top1'] for k in ('First','Middle','Late','Last3','All','EH')},
           'R':rr,'logR':np.log(rr),'R_late':h/(a+eps),'R_middle':s/(m+eps),'A':s-a,
           'R_PR':stats['First']['pr']/stats['Last3']['pr'],'EH_fraction':stats['EH']['energy']/(stats['All']['energy']+stats['EH']['energy'])}
        batch=d[(d.branch==b)&(d.step>t-w)&(d.step<=t)]
        for col in ['entropy','reward','grad','truncation','length']:
            r[col]=batch[col].mean()
            r[col+'_end']=batch[col].iloc[-1]
        joint.append(r)
    groups=pd.DataFrame(rows)
    groups['Z_top1']=groups.groupby(['branch','width','group']).top1.transform(zscore)
    prev=groups[idx+['group','pr']].copy()
    prev.step+=prev.width
    groups=groups.merge(prev.rename(columns={'pr':'pr_prev'}),on=idx+['group'],how='left')
    groups['D_PR']=np.log(groups.pr_prev/groups.pr)
    save(groups,'groups')
    j=pd.DataFrame(joint).merge(groups.loc[groups.group=='Last3',idx+['D_PR']],on=idx)
    save(j,'joint')
    return df,groups,j,d
