from pathlib import Path
import pandas as pd
import numpy as np
from .core import PROJS as projs
out=Path('results')
df,groups,j,d=[pd.read_csv(out/(k+'.csv')) for k in ('matrices','groups','joint','training')]
assert len(j)==63 and len(df)==63*253
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bbc5d2','axes.titlelocation':'left','axes.titleweight':'bold','text.color':'#19324a','xtick.color':'#39516a','ytick.color':'#39516a','axes.prop_cycle':plt.cycler(color=['#037c82','#da592e','#4771bd','#ac3b70','#747e8e'])})
def finish(fig,name,title):
    fig.suptitle(f'{title}   /   {branch}   ·   {width} steps',fontsize=14,fontweight='bold')
    fig.savefig(folder/(name+'.png'),dpi=155)
    pdf.savefig(fig)
    plt.close(fig)
def line(ax,x,y,label,color=None,**kw):
    ax.plot(x,y,'o-',lw=2,ms=5,label=label,color=color,**kw)
    ax.grid(axis='y',alpha=.23)
def decorate(ax,label,percent=False,legend=True):
    ax.set_ylabel(label)
    if percent: ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    if legend: ax.legend(loc='best',fontsize=8,framealpha=.85,ncol=3)
    ax.set_xticks(ts[::max(1,len(ts)//10)])
def heat(data,labels,which,title,name):
    fig,axs=plt.subplots(1,len(which),figsize=(4.9*len(which)+1,9.5),layout='constrained',squeeze=False)
    for ax,(key,heading) in zip(axs.flat,which):
        z=data.pivot(index='label',columns='step',values=key).reindex(index=labels,columns=ts).values
        if np.isnan(z).all():
            ax.text(.5,.5,'Insufficient history',ha='center',transform=ax.transAxes)
            ax.axis('off')
            continue
        limit=np.nanmax(abs(z)) or 1
        pos=key=='top1'
        if key.startswith('Z'): limit=5
        ax.set_facecolor('#e3e8ee')
        im=ax.imshow(np.ma.masked_invalid(z),vmin=0 if pos else -limit,vmax=limit,cmap='viridis' if pos else 'RdBu_r',aspect='auto',interpolation='nearest')
        ax.set_xticks(range(0,len(ts),max(1,len(ts)//12)),ts[::max(1,len(ts)//12)])
        ax.set_yticks(range(len(labels)),labels,fontsize=8)
        ax.set_title(heading)
        ax.set_xlabel('Endpoint step')
        for y in ([6.5,13.5] if len(labels)==21 else [11.5,23.5,32.5]):
            ax.axhline(y,lw=.8,color='white')
        fig.colorbar(im,ax=ax,shrink=.65,format=PercentFormatter(1,decimals=1) if not key.startswith('Z') else None)
    finish(fig,name,title)
with PdfPages(out/'figures.pdf') as pdf:
    for (branch,width),a in j.groupby(['branch','width']):
        if len(a)<2: continue
        folder=out/f'{branch}_{width}'
        folder.mkdir(exist_ok=True)
        ts=a.step.tolist()
        g=groups[(groups.branch==branch)&(groups.width==width)]
        x=df[(df.branch==branch)&(df.width==width)&(df.layer>=33)].copy()
        x['label']=['%d %s'%(i,p) for i,p in zip(x.layer,x.proj)]
        gg=g[g.group.str.match('L[0-9]')].rename(columns={'group':'label'})
        heat(gg,[f'L{i:02}' for i in range(36)],[('top1','Energy-weighted Top1'),('Z_top1','Prior-only robust Z (clipped at 5)')],'01   Layer profile','01_layers')
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
        for k in ('First','Middle','Late','Last3','All'): line(ax,ts,a[k],k)
        decorate(ax,'Weighted Top1',True)
        finish(fig,'02_groups','02   Transformer concentration')
        fig,axs=plt.subplots(2,1,figsize=(9,6),layout='constrained',sharex=True)
        for k,label in [('R','Last3 / First'),('R_late','Late / First'),('R_middle','Last3 / Middle')]: line(axs[0],ts,a[k],label)
        line(axs[1],ts,a.R_PR,'First / Last3')
        for ax,k in zip(axs,['Top1 ratio','Median PR ratio']):
            ax.axhline(1,ls=':',color='gray')
            decorate(ax,k)
        finish(fig,'03_ratios','03   Depth ratios')
        heat(x,[f'{i} {p}' for i in range(33,36) for p in projs],[('top1','Top1'),('delta','Change vs preceding window'),('Z','Prior-only change Z (clipped at 5)')],'04   Last three layers','04_sync')
        fig,axs=plt.subplots(3,1,figsize=(9,8),layout='constrained',sharex=True)
        for ax,ks,title in zip(axs,[['rank1_cos','fro_cos','left_cos','right_cos'],['left_overlap8','right_overlap8','projection_energy'],['gap']],['Cosine','Fraction','Gap']):
            for k in ks: line(ax,ts,a[k],k)
            decorate(ax,title)
        finish(fig,'05_direction','05   Last3 direction medians')
        fig,axs=plt.subplots(5,1,figsize=(10,10),layout='constrained',sharex=True)
        for ax,k,title in zip(axs,['R','sync','rank1_cos','pr'],['Last3 / First','Synchrony','Signed cosine','Median PR']):
            line(ax,ts,a[k],k)
            if k=='sync':
                for z in [2,3,4]:
                    if a[f'sig{z}'].notna().any(): line(ax,ts,a[f'sig{z}'],f'Z > {z}')
                ax.set_ylim(-.05,1.06)
            if k=='rank1_cos': ax.axhline(0,color='gray',ls=':')
            decorate(ax,title,k=='sync',k=='sync')
        log=d[(d.branch==branch)&(d.step>min(ts)-width)]
        ax=axs[-1]
        ax.plot(log.step,log.truncation,color='#da592e',lw=1.25)
        decorate(ax,'Train truncation',True,False)
        ax.set_xlabel('Training step')
        finish(fig,'06_joint','06   Last3 dynamics and rollout behavior')
        fig,axs=plt.subplots(5,1,figsize=(10,9),layout='constrained',sharex=True)
        for ax,k in zip(axs,['EH','reward','entropy','grad','truncation']):
            if k=='EH': line(ax,ts,a.EH,'Tied E/H')
            else:
                ax.plot(log.step,log[k],lw=1,alpha=.6)
                ax.plot(log.step,log[k].rolling(5).mean(),lw=2)
            decorate(ax,'Tied E/H Top1' if k=='EH' else k,k in ('EH','truncation'),False)
        finish(fig,'07_training','07   Tied weights and training logs (5-step trailing means)')
print('figures written')
