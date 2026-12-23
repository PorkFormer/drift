from pathlib import Path
import csv,json,statistics,sys
def rows(p):
    if not p.exists():return []
    return [json.loads(l) for l in p.read_text().splitlines(keepends=True) if l.endswith('\n')]
def compare(root):
    old=Path('/runs/dapo8k_s400_qwen3_1p7b_base_resume300')
    if not old.exists():old=Path('/data/h100/runs')/old.name
    base={r['step']:r['data'] for r in rows(old/'metrics.jsonl')}
    branch={r['step']:r['data'] for r in rows(root/'metrics.jsonl')}
    assert sorted(branch)==list(range(321,321+len(branch)))
    if not branch:return
    vals=[]
    for k in ['actor/grad_norm','actor/entropy','response_length/clip_ratio','response_length/mean',
              'critic/score/mean','train/dynamic_sampling_accept_rate','train/num_gen_batches','timing_s/step',
              'val-core/math_dapo/acc/mean@1','val-core/aime2025/acc/mean@1']:
        steps=[i for i in sorted(branch) if k in branch[i] and k in base[i]]
        if not steps:continue
        a=[base[i][k] for i in steps];b=[branch[i][k] for i in steps]
        vals.append(dict(metric=k,n=len(a),original=statistics.mean(a),intervention=statistics.mean(b),
                         delta=statistics.mean(b)-statistics.mean(a),original_max=max(a),intervention_max=max(b)))
    for v in vals:print(v['metric'],v['n'],round(v['original'],6),round(v['intervention'],6))
    if Path('/runs').is_dir() and root.resolve().parent==Path('/runs'):
        with (root/'training_comparison.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=vals[0]);w.writeheader();w.writerows(vals)
if __name__=='__main__':compare(Path(sys.argv[1]))
