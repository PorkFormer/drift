import sys,json,math
from pathlib import Path
sys.path.insert(0,'/workspace/h100/experiments/qwen3_4b_reproduction')
import run
out=Path.cwd()
rs=list(map(json.loads,open('metrics.jsonl')))
assert [x['step'] for x in rs]==list(range(301,321))
for x in rs:
    m=x['data']
    assert m['audit/unmapped']==0 and m['train/retained_prompt_groups']==256
    for k in ['actor/grad_norm','actor/entropy','actor/pg_loss']:assert math.isfinite(m[k])
events=list(map(json.loads,open('policy_audit.jsonl')))
for tag in ['old','actor']:
    assert {r['rank'] for r in events if r['phase']==tag}==set(range(8))
assert {'rollout','restored','first_response'}<={r['phase'] for r in events}
assert (out/'checkpoints/latest_checkpointed_iteration.txt').read_text().strip()=='320'
run.write_json(out/'verified_checkpoints.json',{'320':run.verify_checkpoint(out,320,8)})
