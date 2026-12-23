import sys,json,math
from pathlib import Path
sys.path.insert(0,'/workspace/h100/experiments/qwen3_4b_reproduction')
import run
out=Path.cwd()
rs=list(map(json.loads,open('metrics.jsonl')))
assert [x['step'] for x in rs]==list(range(321,401))
for x in rs:
    m=x['data']
    assert m['audit/unmapped']==0 and m['train/retained_prompt_groups']==256
    assert m['training/rollout_policy_version']==x['step']-1
    assert all(math.isfinite(v) for v in m.values() if isinstance(v,(float,int)))
events=list(map(json.loads,open('policy_audit.jsonl')))
for tag in ['old','actor']:
    assert {r['rank'] for r in events if r['phase']==tag}==set(range(8))
assert sum(r['phase']=='rollout' for r in events)==8
assert any(r['phase']=='restored' and r['step']==320 for r in events)
assert (out/'checkpoints/latest_checkpointed_iteration.txt').read_text().strip()=='400'
run.write_json(out/'verified_checkpoints.json',{str(i):run.verify_checkpoint(out,i,8) for i in (340,360,380,400)})
