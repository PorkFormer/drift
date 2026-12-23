import time,os,json,shutil,subprocess,math
from pathlib import Path
def read(name):
    p=Path(name)
    return [json.loads(l) for l in p.read_text().splitlines(True) if l.endswith('\n')] if p.exists() else []
def record():
    steps=read('metrics.jsonl')
    replies=read('responses.jsonl')
    events=read('policy_audit.jsonl')
    latest=steps[-1] if steps else {}
    m=latest.get('data',{})
    alerts=[]
    if [r['step'] for r in steps]!=list(range(321,321+len(steps))):alerts.append('step sequence')
    for r in steps:
        data=r['data']
        if any(not math.isfinite(v) for v in data.values() if isinstance(v,(int,float))):alerts.append('nonfinite')
        if data.get('audit/unmapped')!=0 or data.get('train/retained_prompt_groups')!=256:alerts.append('response audit')
    for key,limit in [('actor/grad_norm',6),('response_length/clip_ratio',.20),('audit/special_rate',.20)]:
        if m.get(key,0)>limit:alerts.append(key)
    if any(r['unmapped'] for r in replies):alerts.append('unmapped')
    size=shutil.disk_usage('.').free/2**30
    if size<10:alerts.append('disk')
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=12).splitlines()
    except Exception as e:
        gpu=[];alerts.append(str(e))
    result=dict(time=time.time(),completed=latest.get('step'),last_batch=replies[-1] if replies else None,
               free_GiB=round(size,2),gpu=gpu,events=len(events),alerts=alerts)
    with open('monitor.jsonl','a') as f:f.write(json.dumps(result)+'\n')
while True:
    record()
    if Path('exit.txt').exists() or not Path('/proc/'+Path('driver.pid').read_text().strip()).exists():break
    time.sleep(120)
