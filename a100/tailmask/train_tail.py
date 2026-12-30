"""Resume Mask267 with loss-only tail masking."""
import csv
from a100.audit import summarize
from a100.train import require
import os,json,socket,runpy
from pathlib import Path
import torch,ray
from omegaconf import OmegaConf
from a100.site import ROOT,sha,CONFIG_SHA,CONFIG,SOURCE
from a100.train import gate,verify_hardware,verify_source,read
from a100.weights import lineage,digest
from verl.experimental.natural_continuation_boundary_return.main_dapo_boundary_return import BoundaryReturnTaskRunner
from verl.trainer.main_ppo import run_ppo

class TailRunner(BoundaryReturnTaskRunner):
    def run(self,config):
        from verl.experimental.natural_continuation_boundary_return.dapo_trainer import RayDAPOBoundaryReturnTrainer as T
        from quality import update
        original = T._update_actor
        T._update_actor = lambda trainer,batch: update(trainer,batch,original)
        try:
            return super().run(config)
        finally:
            T._update_actor = original

if __name__=='__main__':
    out=Path.cwd()
    arm=os.environ.get('ENTRY_ARM')
    assert arm in (None,'sequence','entry64')
    fixed=os.environ.get('FIXED_L2')=='1'
    assert not (fixed and arm)
    start=150 if fixed else (185 if arm else 170)
    parent=ROOT/'runs'/('4161363' if arm else '4140932')
    src=lineage(SOURCE if fixed else parent/f'checkpoints/global_step_{start}')
    proof=read(parent/'completed.json')
    meta=read(parent/'filter_config.json')
    assert verify_source(src,fixed)==start and sha(CONFIG)==CONFIG_SHA
    assert proof['actual_updates']==(480 if arm else 800)
    assert meta['implementation']==proof['implementation']==sha(out/'source/manifest.sha256')
    assert proof['mask267'] and not proof['rule']['enabled'] and proof['stop_step']==200
    devices=[torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    verify_hardware(devices,'formal','gsn20',socket.gethostname().split('.')[0],os.environ['SLURM_JOB_PARTITION'])
    cfg=OmegaConf.load(parent/'resolved.yaml')
    assert cfg.trainer.del_local_ckpt_after_load is False and cfg.trainer.resume_mode=='resume_path'
    cfg.trainer.resume_from_path=str(src)
    cfg.trainer.default_local_dir=str(out/'checkpoints')
    cfg.trainer.experiment_name='tailmask_'+out.name
    cfg.actor_rollout_ref.rollout.trace.experiment_name=cfg.trainer.experiment_name
    cfg.ray_kwargs.ray_init._temp_dir='/tmp/dapo-ray-'+out.name
    cfg.trainer.val_before_train=False
    meta.update(output=str(out),initial=fixed,resume_source=str(src),resume_step=start,resume_updates=0, fresh_adam=True, decision_interval=None if arm or fixed else 5,
                stop_step=200,run_id=cfg.trainer.experiment_name,tail_mask=True,
                extension=sha(out/'extension.sha256'),hardware=[d.name for d in devices],
                memory_bytes=[d.total_memory for d in devices])
    if arm:
        assert proof['fresh_adam'] and read(parent/'decision_185.json')['next_level']==3
        meta.update(entry_arm=arm,checkpoint_stage='pre_L3',fixed_level=3)
    if fixed:
        meta.update(fixed_level=2,checkpoint_stage='pre_anomaly')
    actor = cfg.actor_rollout_ref.actor
    actor.checkpoint.load_contents=['model','extra']
    cfg.trainer.save_freq=5
    assert actor.policy_loss.loss_mode=='vanilla' and actor.loss_agg_mode=='token-mean'
    assert actor.entropy_coeff==0 and not actor.use_kl_loss
    from quality import masked, decoder
    data=torch.load(ROOT/'runs/4147534/batch.pt',map_location='cpu',weights_only=False)
    _,check=masked(data,decoder(src/'actor/huggingface/tokenizer.json'),data['acc'],2 if fixed else 1)
    if fixed:
        assert check['level']==2 and check['broken']==333 and check['tokens']==8426416
        assert 0 < check['tail_tokens'] < 2648393
    else:
        assert (check['broken'],check['tail_tokens'],check['tokens'])==(329,1225609,8426416)
    print('REPLAY_PASS',check['broken'],check['tail_tokens'],flush=True)
    del data,_
    from a100 import runtime
    assert Path(runtime.__file__).resolve()==out/'a100/runtime.py'
    gate(out,meta,[ROOT/'runs'/str(i) for i in (4108548,4108549,4108550)])
    file=out/'filter_config.json'
    file.write_text(json.dumps(meta,indent=2))
    os.environ.update(DRIFT_FILTER_CONFIG=str(file),VERL_FILE_LOGGER_PATH=str(out/'metrics.jsonl'),
                      WANDB_DIR=str(out),TOKENIZERS_PARALLELISM='false')
    OmegaConf.save(cfg,out/'resolved.yaml',resolve=True)
    entry=runpy.run_path(str(out/'source/experiments/qwen3_4b_reproduction/run.py'))
    entry['validate_config'](cfg)
    try:run_ppo(cfg,task_runner_class=ray.remote(num_cpus=1)(TailRunner))
    finally:
        ray.shutdown()
        summarize(out)
    stop = meta["stop_step"]
    for step in range(meta["resume_step"] + 1, stop + 1):
        if step == stop or (meta["phase"] == "formal" and step % 5 == 0):
            verify_source(out / f"checkpoints/global_step_{step}", False)
    with (out / "update_metrics.csv").open() as f:
        records = list(csv.DictReader(f))
    count = (stop - meta["resume_step"]) * meta["updates_per_step"]
    require(
        len(records) == count
        and int(records[-1]["global_optimizer_update"]) == meta["resume_updates"] + count,
        "incomplete updates",
    )
    require(
        len(read(out / "restore_ranks.json")) == 8 and (out / "restore_data.json").is_file(),
        "incomplete engine or sampler restore",
    )
    require(
        (out / "restored.jsonl").is_file() and not (out / "failure.jsonl").exists(),
        "missing restore or failure",
    )
    from a100.ppo_spectrum import verify_steps

    meta["ppo_spectrum_steps"] = verify_steps(out, meta)
    if meta["mask267"]:
        from a100.policy_support import verify
        verify(out)
        if meta["rule"]["kind"] == "cumulative_diagnostic":
            require(not meta["rule"]["enabled"] and all(
                r["filter_triggered"] == "False" and float(r["norm_actual_minus_proposed"]) == 0
                for r in records), "mask267 diagnostic modified an AdamW candidate")
    reports = [read(out/f'tail_{i}.json') for i in range(start+1,201)]
    assert all(r['rows']==2048 for r in reports)
    if arm:
        assert all(r['arm']==arm and r['level']==3 for r in reports)
        meta['entry_tokens']=sum(r['entry_tokens'] for r in reports)
        assert (meta['entry_tokens']>0)==(arm=='entry64')
    elif fixed:
        assert all(r['level']==2 for r in reports)
        with (out/'stability.csv').open() as f:
            assert [int(r['step']) for r in csv.DictReader(f)]==list(range(151,201))
    else:
        meta['decisions']=[read(out/f'decision_{i}.json') for i in range(175,201,5)]
    meta['removed_nonzero']=sum(r['removed_nonzero'] for r in reports)
    meta.update(actual_updates=count, triggers=sum(r["filter_triggered"] == "True" for r in records))
    (out / "completed.json").write_text(json.dumps(meta, indent=2))


