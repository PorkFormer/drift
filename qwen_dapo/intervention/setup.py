from pathlib import Path
import shutil,os,sys,tempfile,json
from omegaconf import OmegaConf
out=Path(os.environ['MASK267_OUT'])
orig=Path('/runs/dapo8k_s400_qwen3_1p7b_base_resume300')
src=Path('/workspace/h100/verl/verl')
base=out/'code'/'verl'
shutil.copytree(src,base,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
def patch(rel,old,new):
    p=base/rel
    text=p.read_text()
    assert text.count(old)==1,(p,text.count(old))
    newtext=text.replace(old,new)
    compile(newtext,str(p),'exec')
    p.write_text(newtext)
fs='workers/engine/fsdp/transformer_impl.py'
key='        distillation_use_topk = tu.get_non_tensor_data(data=micro_batch, key="distillation_use_topk", default=False)\n\n        if calculate_sum_pi_squared and use_fused_kernels:'
patch(fs,key,'        assert use_remove_padding and not use_fused_kernels, "unexpected policy path"\n'+key)
key='                logits_rmpad.div_(temperature_rmpad.clamp(min=1e-8).unsqueeze(-1).to(logits_rmpad.dtype))'
patch(fs,key,key+'''
                from guard267 import train_mask
                train_mask(logits_rmpad, input_ids_rmpad_rolled)''')
roll='workers/rollout/vllm_rollout/utils.py'
key='        logits[..., vocab_size:] = float("-inf")'
patch(roll,key,key+'''
        from guard267 import audit
        assert vocab_size == 151669 and logits.shape[-1] == 151936
        audit('rollout',limit=vocab_size,width=logits.shape[-1])''')
server='workers/rollout/vllm_rollout/vllm_async_server.py'
key='        token_ids = final_res.outputs[0].token_ids'
patch(server,key,key+'''
        from guard267 import audit
        if token_ids and max(token_ids) >= 151669:
            raise RuntimeError("rollout emitted unmapped token")
        audit("first_response",length=len(token_ids))''')
trainer='experimental/probe_credit/dapo_trainer.py'
key='        self._load_checkpoint()'
patch(trainer,key,key+'''
        assert self.global_steps == 300
        from guard267 import audit, response_stats
        audit("restored",step=self.global_steps)''')
key='                    total_generated_response_tokens += normal_tokens'
patch(trainer,key,key+'''
                    response_stats(candidate,self.global_steps,num_gen_batches)''')
key='                    batch = self._prepare_final_retained_batch(batch, metrics, timing_raw)'
patch(trainer,key,key+'''
                    stats267 = response_stats(batch,self.global_steps,"retained")
                    metrics["audit/unmapped"] = stats267["unmapped"]
                    metrics["audit/special_rate"] = stats267["special"]/stats267["n"]''')
cfg=OmegaConf.load(orig/'resolved_config.yaml')
assert cfg.trainer.resume_mode=='resume_path' and not cfg.trainer.del_local_ckpt_after_load
ckpt=Path(cfg.trainer.resume_from_path)
assert ckpt==Path('/runs/dapo8k_s300_qwen3_1p7b_base_fast8m/checkpoints/global_step_300')
assert (ckpt/'data.pt').stat().st_size and cfg.actor_rollout_ref.actor.optim.lr_scheduler_type=='constant'
for kind in ('model','optim','extra_state'):
    for r in range(8):assert (ckpt/'actor'/f'{kind}_world_size_8_rank_{r}.pt').stat().st_size
assert shutil.disk_usage(out).free > 40*(1<<30)
cfg.trainer.total_training_steps=320
cfg.actor_rollout_ref.actor.optim.total_training_steps=320
cfg.trainer.experiment_name=out.name
cfg.actor_rollout_ref.rollout.trace.experiment_name=out.name
cfg.trainer.default_local_dir=str(out/'checkpoints')
cfg.trainer.logger=['console','file']
cfg.ray_kwargs.ray_init._temp_dir=tempfile.mkdtemp(prefix='qmask-')
env=cfg.ray_kwargs.ray_init.runtime_env.env_vars
env.WANDB_NAME=out.name
env.WANDB_DIR=str(out/'wandb')
env.VERL_FILE_LOGGER_PATH=str(out/'metrics.jsonl')
for k in ('PYTHONPATH','VERL_ROOT','MASK267_OUT'):env[k]=os.environ[k]
OmegaConf.save(cfg,out/'resolved_config.yaml',resolve=True)
shutil.copyfile(orig/'local_assets.json',out/'local_assets.json')
