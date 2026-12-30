import csv
import json

def record(root,step,metrics):
    def last(name):
        with (root/f'{name}.jsonl').open() as stream:
            return json.loads(list(stream)[-1])
    im=last('im_end')
    e=last('base_energy')
    spec=last('ppo_spectrum')
    assert im['step']==e['step']==spec['ppo_outer_step']==step
    if (root/'direction.jsonl').exists():
        d=last('direction')
        assert d['step']==step and d['update']==spec['last_update']
        extra={k:d[k] for k in ('projected','A_before','A_after','beta','correction_energy','cos_before','actual_energy','proposed_energy')}
        updates=[d]
    else:
        with (root/'radius.jsonl').open() as f:
            updates=list(map(json.loads,list(f)[-16:]))
        assert len(updates)==16 and all(x['step']==step for x in updates)
        extra=dict(projected=sum(r['projected'] for r in updates),min_alpha=min(r['alpha'] for r in updates),
                   correction_energy=sum(r['correction_energy'] for r in updates))
    row=dict(step=step,adam_step=updates[-1]['update'],acceptance=metrics['train/dynamic_sampling_accept_rate'],
             ppo_reward=metrics['critic/rewards/mean'],ppo_length=metrics['response_length/mean'],
             ppo_cap=metrics['response_length/clip_ratio'],entropy=metrics['actor/entropy'],
             grad_norm=metrics['actor/grad_norm'],rho=spec['ppo_rho'],delta_fro=spec['ppo_norm_fro'],
             right_cosine=spec['ppo_right_cosine'],base_distance=e['all253']**.5,
             base_eh=e['EH'],base_backbone=e['backbone'],base_last3=e['last3'],
             **extra,
             math_dapo=metrics.get('val-core/math_dapo/acc/mean@1'),aime2025=metrics.get('val-core/aime2025/acc/mean@1'))
    for prefix,stats in [('raw',im['generated']),('ppo',im['entropy'])]:
        a=stats['all']
        n=a['trajectories']
        row.update({prefix+'_dominant':a['dominant_suffix']/n,prefix+'_unmapped':a['with_unmapped'],
                    prefix+'_continued':a['continued'],prefix+'_unmapped_tokens':a['unmapped']})
        if prefix=='raw':
            row.update(raw_cap=stats['capped']['trajectories']/n,raw_length=a['response_tokens']/n)
    with (root/'stability.csv').open('a',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(row))
        if not stream.tell():w.writeheader()
        w.writerow(row)
