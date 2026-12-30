"""Append one retained and raw-pool summary after each complete PPO step."""
import csv
import json

def record(root,step,metrics):
    def load(name):
        return json.loads((root/name).read_text())
    def ratio(a,b):
        return a/b if b else None
    def last(name):
        with (root/name).open() as f:
            return json.loads(list(f)[-1])
    tail=load(f'tail_{step}.json')
    spec=last('ppo_spectrum.jsonl')
    im=last('im_end.jsonl')
    assert tail['level']==2 and tail['step']==spec['ppo_outer_step']==im['step']==step
    raw=im['generated']; allr=raw['all']; cap=raw['capped']
    n=allr['trajectories']
    samples=[load(f'im_end/{step}_candidate_{i}.json')['all'] for i in range(1,int(metrics['train/num_gen_batches'])+1)]
    assert not allr['continued'] and not allr['with_unmapped']
    e=im['entropy']['all']; ec=im['entropy']['capped']
    m=e['response_tokens']; c=ec['response_tokens']
    row=dict(step=step,level=2,adam_step=spec['last_update'],
        raw_groups=metrics['train/generated_prompt_groups'],
        accepted_groups=metrics['train/generated_prompt_groups']-metrics['train/filtered_prompt_groups'],
        retained_groups=metrics['train/retained_prompt_groups'],
        acceptance=metrics['train/dynamic_sampling_accept_rate'],
        raw_reward=sum(x['reward_other']*x['trajectories'] for x in samples)/n,
        raw_length=allr['response_tokens']/n,raw_cap=cap['trajectories']/n,
        raw_dominant=allr['dominant_suffix']/n,
        raw_cap_or_dominant=(cap['trajectories']+allr['dominant_suffix']-cap['dominant_suffix'])/n,
        raw_unmapped=allr['with_unmapped'],raw_continued=allr['continued'],
        ppo_reward=metrics['critic/rewards/mean'],ppo_length=metrics['response_length/mean'],
        ppo_cap=metrics['response_length/clip_ratio'],ppo_capped=ec['trajectories'],
        ppo_dominant=e['dominant_suffix']/e['trajectories'],
        ppo_unmapped=e['with_unmapped'],ppo_continued=e['continued'],
        entropy=metrics['actor/entropy'],capped_entropy=ec['mapped_entropy'],
        uncapped_entropy=ratio(e['mapped_entropy']*m-(ec['mapped_entropy'] or 0)*c,m-c),
        uncapped_length=ratio(m-c,e['trajectories']-ec['trajectories']),
        grad_norm=metrics['actor/grad_norm'],ppo_kl=metrics['actor/ppo_kl'],clipfrac=metrics['actor/pg_clipfrac'],
        lr=metrics.get('actor/lr'),loss=metrics['actor/loss'],rho=spec['ppo_rho'],delta_fro=spec['ppo_norm_fro'],
        sigma1=spec['ppo_sigma1'],right_cosine=spec['ppo_right_cosine'],residual=spec['ppo_residual'],
        flagged=tail['broken'],flagged_correct=tail['correct_broken'],
        flagged_capped=sum(n==8192 for i,k,n in tail['cuts']),
        masked_tokens=tail['tail_tokens'],masked_fraction=tail['tail_tokens']/m,
        removed_nonzero=tail['removed_nonzero'],remaining_tokens=m-tail['tail_tokens'],
        math_dapo=metrics.get('val-core/math_dapo/acc/mean@1'),aime2025=metrics.get('val-core/aime2025/acc/mean@1'))
    with (root/'stability.csv').open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if not f.tell():writer.writeheader()
        writer.writerow(row)
