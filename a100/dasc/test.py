import os,sys
from pathlib import Path
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from .core import control,stats,name,PARAMS
from .windows import Windows
from .shards import Matrices,KEYS,LAST


def test(device):
    torch.manual_seed(4)
    net=nn.Module()
    for k in KEYS:
        m=net
        for n in name(*k).split('.')[:-1]:
            if not hasattr(m,n): m.add_module(n,nn.Module())
            m=getattr(m,n)
        m.weight=nn.Parameter(torch.randn(11,9))
    originals={k:net.get_parameter(name(*k)).detach().clone() for k in KEYS}
    fsdp=FSDP(net.to(device),device_id=device,use_orig_params=False)
    with FSDP.summon_full_params(fsdp,writeback=False):
        assert torch.equal(fsdp.module.get_parameter(name(*KEYS[0])).cpu(),originals[KEYS[0]])
    opt=torch.optim.AdamW(fsdp.parameters())
    routing=Matrices(fsdp,opt)
    init=routing.transfer()
    assert all(torch.equal(v,originals[k]) for k,v in init.items())
    hist={k:torch.randn_like(x)*.01 for k,x in init.items() if 0<=k[0]<12 or k[0]>=33}
    curr={k:v+torch.randn_like(v)*.01 for k,v in init.items()}
    for k in curr:
        if k in LAST: curr[k][0,0]+=.4
    with torch.no_grad():
        base={k:x.clone() for k,x in hist.items()}
        changed,info,*_=control(init,curr,hist,device)
        assert info['applied'] and info['after']<info['before'] and info['correction_ratio']<=.2
        _,scalar,*_=control(init,curr,base,device,mode="scalar")
        assert abs(info["matched_scale"]-scalar["matched_scale"])<1e-6
        routing.transfer(changed,LAST)
        actual=routing.transfer()
        assert all(torch.equal(x,changed.get(k,init[k])) for k,x in actual.items())
        a=torch.randn(9,13,device=device)
        sv=torch.linalg.svdvals(a.double())
        assert abs(stats(a)[0]['top1']-(sv[0]**2/sv.square().sum()).item())<1e-9
        monitor=Windows(init,device,Path.cwd())
        for t in range(151,156):
            monitor.measure(t,{k:v+(-1)**t*(curr[k]-v) for k,v in init.items()})
        if dist.get_rank()==0:
            import json
            rows=json.loads(Path('windows_155.json').read_text())
            assert len(rows)==253 and all(r['fro_cos']<-.99 and r['rank1_cos']<-.99 and r['K5']<.05 for r in rows)
            print('DASC_PASS',device,dist.get_world_size(),info,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='gpu':
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dev=torch.device('cuda',torch.cuda.current_device())
    else: dev=torch.device('cpu')
    dist.init_process_group('nccl' if dev.type=='cuda' else 'gloo')
    test(dev)
    if not dist.get_rank():
        import json
        from .report import live,fields
        root=Path.cwd()
        for t in range(151,156):
            with (root/"controller.jsonl").open("a") as f: f.write(json.dumps(dict(step=t,update=16*t))+"\n")
            live(root,t,dict.fromkeys(fields.values(),.25))
        assert "truncation_5" in json.loads((root/"health.jsonl").read_text().splitlines()[-1])["flags"]
        print("DASC_REPORT_PASS",flush=True)
    dist.barrier()
    dist.destroy_process_group()
