from pathlib import Path
from omegaconf import OmegaConf
import json,os,shutil,tempfile,subprocess
out=Path(os.environ['MASK267_OUT'])
prev=Path('/runs/dapo8k_s320_qwen3_1p7b_base_mask267_from300')
assert out!=prev and (prev/'exit.txt').read_text().strip()=='phase=complete exit=0'
assert not (out/'checkpoints').exists() and not (out/'metrics.jsonl').exists()
checkpoint=prev/'checkpoints/global_step_320'
assert (prev/'checkpoints/latest_checkpointed_iteration.txt').read_text().strip()=='320'
expected=json.loads((prev/'verified_checkpoints.json').read_text())['320']
assert expected['files']==25 and expected['hf_tensors']==310
assert shutil.disk_usage(out).free>4*expected['bytes']+(4<<30)
mem=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
assert len(mem)==8 and min(map(int,mem))>=39000
for file in ['guard267.py','preflight.py','eval.sh','refs.json','panel.json','math_dapo.py']:
    shutil.copyfile(prev/'code'/file,out/'code'/file)
shutil.copytree(prev/'code/verl',out/'code/verl',ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
trainer=out/'code/verl/experimental/probe_credit/dapo_trainer.py'
text=trainer.read_text()
assert text.count('assert self.global_steps == 300')==1
trainer.write_text(text.replace('assert self.global_steps == 300','assert self.global_steps == 320'))
cfg=OmegaConf.load(prev/'resolved_config.yaml')
assert cfg.trainer.total_training_steps==320 and cfg.trainer.save_freq==20 and cfg.trainer.test_freq==10
assert cfg.trainer.resume_mode=='resume_path' and not cfg.trainer.del_local_ckpt_after_load
assert cfg.actor_rollout_ref.actor.optim.lr_scheduler_type=='constant'
assert cfg.trainer.max_actor_ckpt_to_keep>=4
cfg.trainer.resume_from_path=str(checkpoint)
cfg.trainer.total_training_steps=400
cfg.actor_rollout_ref.actor.optim.total_training_steps=400
cfg.trainer.experiment_name=out.name
cfg.actor_rollout_ref.rollout.trace.experiment_name=out.name
cfg.trainer.default_local_dir=str(out/'checkpoints')
cfg.ray_kwargs.ray_init._temp_dir=tempfile.mkdtemp(prefix='qmask400-')
env=cfg.ray_kwargs.ray_init.runtime_env.env_vars
env.WANDB_NAME=out.name
env.WANDB_DIR=str(out/'wandb')
env.VERL_FILE_LOGGER_PATH=str(out/'metrics.jsonl')
for k in ('PYTHONPATH','VERL_ROOT','MASK267_OUT'):env[k]=os.environ[k]
OmegaConf.save(cfg,out/'resolved_config.yaml',resolve=True)
shutil.copyfile(prev/'local_assets.json',out/'local_assets.json')
