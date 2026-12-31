import json
from pathlib import Path
import pandas as pd
import numpy as np
from .aggregate import aggregate

fields=dict(reward='critic/rewards/mean',entropy='actor/entropy',grad='actor/grad_norm',
            truncation='response_length/clip_ratio',length='response_length/mean')
optional='rank1_cos left_cos right_cos fro_cos left_overlap8 right_overlap8 projection_energy K3 K5'.split()


def live(root,t,metrics):
    ctrl=json.loads((root/'controller.jsonl').read_text().splitlines()[-1])
    assert ctrl['step']==t and ctrl['update']==16*t
    row=dict(step=t,policy=t-1,branch=ctrl.get('mode','dasc'),**{k:float(metrics[v]) for k,v in fields.items()})
    with (root/'behavior.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
    d=pd.read_json(root/'behavior.jsonl',lines=True)
    assert d.step.tolist()==list(range(151,t+1))
    frame=pd.DataFrame([r for i in range(151,t+1) for r in json.loads((root/f'windows_{i}.json').read_text())])
    for k in optional:
        if k not in frame: frame[k]=np.nan
    assert (frame.groupby(['width','step']).key.nunique()==253).all()
    frame=frame.sort_values(['width','step','layer','proj'])
    df,groups,j,d=aggregate(frame,d,root)
    latest=j[j.step==t].copy()
    for k in ['up','M','count3','rank1_cos','D_PR']:
        if k not in latest: latest[k]=np.nan
    one=latest[latest.width==1].iloc[0]
    alarms=[]
    if one.up==21: alarms.append('sync21')
    if one.count3>=11: alarms.append('majority_Z3')
    if one.EH>=.98: alarms.append('EH98')
    if len(d)>=5 and d.truncation.tail(5).ge(.10).all(): alarms.append('truncation_5')
    snapshot=dict(**row,controller=ctrl,flags=alarms,windows=json.loads(latest.to_json(orient='records')))
    with (root/'health.jsonl').open('a') as f: f.write(json.dumps(snapshot,allow_nan=False)+'\n')
    print('DASC_HEALTH',json.dumps(snapshot),flush=True)
    if t%10==0:
        ref=pd.read_csv(root/'source/vanilla.csv')
        cols='width step First Last3 R pr up M rank1_cos fro_cos EH entropy reward grad truncation'.split()
        paired=j.reindex(columns=cols).merge(ref.loc[ref.branch.eq('replay'),cols],on=['width','step'],
                                            suffixes=('_'+row['branch'].upper(),'_Vanilla'))
        paired.to_csv(root/'results/comparison.csv',index=False)
    return df,groups,j,d
