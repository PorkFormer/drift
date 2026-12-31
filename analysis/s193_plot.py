"""Align candidate statistics to the deployed behavior policy, not the next update."""
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
out=root/'a100/results_s150_s200/s193_failure'
d=pd.read_csv(out/'steps.csv')
fig,axs=plt.subplots(4,1,figsize=(11,10),sharex=True,layout='constrained')
for job,label,color in [(4132943,'V2-A · original EOS','#8797ad'),(4137296,'V2-B · dual stop','#006d77')]:
    sub=d[(d.job==job)&(d.policy<=192)]
    f=root/'runs'/str(job)
    spec=pd.read_json(f/'ppo_spectrum.jsonl',lines=True)
    df=sub.merge(spec,left_on='policy',right_on='ppo_outer_step',how='left')
    assert (df.step==df.policy+1).all()
    for ax,key,name,scale in zip(axs,['marker_rate','accuracy','eligible_rate','ppo_rho'],
                  ['Responses with <|im_end|>','Correct responses','Mixed-accuracy groups','PPO displacement top-1 energy share'],[100]*4):
        ax.plot(df.policy,df[key]*scale,color=color,marker='.',lw=2,label=label)
        ax.set_ylabel('%')
        ax.set_title(name,loc='left',fontsize=11)
        ax.grid(alpha=.18)
        ax.set_xlim(150,192.5)
        ax.set_ylim(-2,104)
for ax in axs:
    ax.axvline(192,color='#ba4720',ls=':',lw=1)
axs[0].legend(loc='upper left')
axs[2].axhline(10,ls='--',color='#ba4720')
axs[2].text(151,12,'10% required across ten batches',color='#ba4720')
axs[-1].set_xlabel('Actor version S(t)    ·    candidate responses generated at step t+1')
fig.suptitle('Qwen3-4B   /   S192 policy produced too few usable groups at S193',fontsize=15)
fig.savefig(out/'behavior.png',dpi=160)
for job,h in pd.read_csv(out/'history.csv').groupby('job'):
    print(job,h.step.min(),h.step.max(),h.length.min(),h.accept.min(),h.batches.max())
