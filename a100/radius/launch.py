"""Standalone Vanilla S150 replay. Only the post-Adam radius hook changes updates."""
import csv
import json
import os
import runpy
import socket
import sys
from pathlib import Path
import torch
from omegaconf import OmegaConf
from a100.site import ROOT, SOURCE, sha
from a100.train import build, gate, verify_hardware, verify_source, read
from a100.audit import summarize
from a100.ppo_spectrum import verify_steps
from .project import BASE, RADIUS, TOL


def prepare(out):
    cfg, meta = build(out, 'formal', 'cumulative_diagnostic')
    actor, roll = cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.rollout
    assert cfg.data.gen_batch_size == cfg.data.train_batch_size == 256 and roll.n == 8
    assert actor.ppo_mini_batch_size == 16 and roll.response_length == 8192 and not roll.ignore_eos
    assert roll.boundary_return.mode == 'off' and actor.loss_agg_mode == 'token-mean'
    assert actor.policy_loss.loss_mode == 'vanilla' and not actor.use_kl_loss and actor.entropy_coeff == 0
    assert not meta['mask267'] and meta['seed'] == 42 and meta['resume_source'] == str(SOURCE)
    assert meta['initial'] and meta['resume_step']==150 and meta['updates_per_step']==16
    actor.checkpoint.load_contents = ['model','extra']
    assert set(actor.checkpoint.save_contents)=={'model','optimizer','extra'}
    cfg.trainer.val_before_train = False
    cfg.trainer.save_freq = 5
    cfg.trainer.experiment_name = 'base_radius_' + out.name
    roll.trace.experiment_name = cfg.trainer.experiment_name
    meta['rule']['enabled'] = False
    meta.update(mode='base_radius',target='gsn20',stop_step=200,run_id=cfg.trainer.experiment_name,
                fresh_adam=True,resume_updates=0,train_stop_token_ids=[],native_eos=151643,
                tail_mask=False,base=str(BASE),radius=RADIUS,threshold_basis='global_253_fixed',
                windows=[1,5,10,15,20,50],projection_interval='adamw_update')
    if (out/'source/DIRECTION').exists():
        from .direction import K, THRESHOLD, STRENGTH
        cfg.trainer.save_freq=10
        cfg.trainer.experiment_name='direction10_'+out.name
        roll.trace.experiment_name=cfg.trainer.experiment_name
        del meta['radius']
        meta.update(mode='direction10',run_id=cfg.trainer.experiment_name,window=K,
                    threshold=THRESHOLD,strength=STRENGTH,threshold_basis='global_253_A10',
                    projection_interval='ppo_step')
    return cfg,meta


def main():
    out = Path.cwd()
    cfg,meta = prepare(out)
    direction = meta['mode']=='direction10'
    entry = runpy.run_path(str(out/'source/experiments/qwen3_4b_reproduction/run.py'))
    entry['validate_config'](cfg)
    if sys.argv[1:] == ['check']:
        from a100.runtime import Adapter
        from .project import RadiusAdapter
        from .direction import DirectionAdapter
        assert Adapter is (DirectionAdapter if direction else RadiusAdapter)
        print('CONFIG_PASS',meta['mode'],meta.get('radius',meta.get('threshold')),cfg.trainer.resume_from_path)
        return
    assert __debug__ and len(sys.argv)==1
    if direction and (out/'source/EARLY175').exists():
        from .s175 import authorize
        meta['radius_early_stop']=authorize(ROOT/'runs/4168621',out.name)
    elif direction:
        prior=read(ROOT/'runs/4168621/completed.json')
        assert prior['mode']=='base_radius' and prior['actual_updates']==800
        assert read(ROOT/'runs/4168622/evaluation.json')['checkpoint']==str(ROOT/'runs/4168621/checkpoints/global_step_200')
    previous=read(ROOT/'runs/4164797/completed.json')
    assert previous['stop_step']==200 and previous['actual_updates']==800 and previous['fixed_level']==2
    assert read(ROOT/'runs/4164801/evaluation.json')['checkpoint']==str(ROOT/'runs/4164797/checkpoints/global_step_200')
    devices=[torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    verify_hardware(devices,'formal','gsn20',socket.gethostname().split('.')[0],os.environ['SLURM_JOB_PARTITION'])
    meta.update(hardware=[d.name for d in devices],memory_bytes=[d.total_memory for d in devices],
                torch=str(torch.__version__),cuda=torch.version.cuda)
    gate(out,meta,[ROOT/'runs'/str(i) for i in (4108548,4108549,4108550)])
    OmegaConf.save(cfg,out/'resolved.yaml',resolve=True)
    meta['config_sha']=sha(out/'resolved.yaml')
    file=out/'filter_config.json'
    file.write_text(json.dumps(meta,indent=2))
    os.environ.update(DRIFT_FILTER_CONFIG=str(file),VERL_FILE_LOGGER_PATH=str(out/'metrics.jsonl'),
                      WANDB_DIR=str(out),TOKENIZERS_PARALLELISM='false')
    print('EXPERIMENT_START',meta,flush=True)
    try:
        entry['child'](str(out/'resolved.yaml'))
    finally:
        summarize(out)
    for step in range(150+cfg.trainer.save_freq,201,cfg.trainer.save_freq):
        verify_source(out/f'checkpoints/global_step_{step}',False)
    def rows(key):
        return list(map(json.loads,(out/f'{key}.jsonl').read_text().splitlines()))
    assert len(read(out/'restore_ranks.json'))==8 and read(out/'restore_data.json')['first_batch_size']==256
    assert not (out/'failure.jsonl').exists() and not list(out.glob('mask267_*.json'))
    assert [r['step'] for r in rows('base_energy')]==list(range(151,201))
    assert [r['step'] for r in rows('im_end')]==list(range(151,201))
    assert [int(r['step']) for r in csv.DictReader((out/'stability.csv').open())]==list(range(151,201))
    assert [r['global_optimizer_update'] for r in rows('updates')]==list(range(1,801))
    assert all(not r['filter_triggered'] and not r['optimizer_step_skipped'] for r in rows('updates'))
    if direction:
        projected=rows('direction')
        assert not (out/'radius.jsonl').exists()
        assert [r['update'] for r in rows('adam_energy')]==list(range(1,801))
        assert [r['step'] for r in projected]==list(range(151,201))
        for r in projected:
            assert r['ready']==(r['step']>=160)
            assert r['projected']==(r['ready'] and r['A_before']>meta['threshold'] and r['dot_before']>0)
        assert all(abs(r['actual_energy']-s['energy']['all253'])<1e-8 for r,s in
                   zip(projected,(x for x in rows('windows') if x['width']==1),strict=True))
    else:
        projected=rows('radius')
        assert [r['update'] for r in projected]==list(range(1,801))
        assert all(r['radius_after']<=RADIUS+TOL for r in projected)
    windows=rows('windows')
    for w in meta['windows']:
        assert [r['end'] for r in windows if r['width']==w]==list(range(150+w,201,1 if w==1 else 5))
    assert all(abs(r['energy']['EH']-s['ppo_energy'])<1e-8 for r,s in
               zip((r for r in windows if r['width']==1),rows('ppo_spectrum'),strict=True))
    triggers=sum(r['projected'] for r in projected)
    meta.update(actual_updates=800,triggers=triggers,activated=bool(triggers),ppo_spectrum_steps=verify_steps(out,meta))
    (out/'completed.json').write_text(json.dumps(meta,indent=2))
    print('EXPERIMENT_COMPLETE',triggers)

if __name__=='__main__':
    main()
