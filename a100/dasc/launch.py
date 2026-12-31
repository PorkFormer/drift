"""S150 -> S200 DASC, original Vanilla schedule and sampler."""
import json,os,runpy,socket,sys
from pathlib import Path
import torch
from omegaconf import OmegaConf
from a100.site import SOURCE,FIRST,sha
from a100.train import build,verify_hardware
from .runtime import free
from .core import PARAMS


def prepare(out,mode,available):
    assert __debug__ and mode in ('dasc','scalar') and not (out/'checkpoints').exists()
    cfg,meta=build(out,'formal','vanilla')
    actor=cfg.actor_rollout_ref.actor
    roll=cfg.actor_rollout_ref.rollout
    assert cfg.data.gen_batch_size==cfg.data.train_batch_size==256 and roll.n==8
    assert actor.ppo_mini_batch_size==16 and roll.response_length==8192 and not roll.ignore_eos
    assert roll.boundary_return.mode=='off' and actor.loss_agg_mode=='token-mean'
    assert cfg.trainer.test_freq==cfg.trainer.save_freq==10 and meta['seed']==42
    for ck in (SOURCE,FIRST/'checkpoints/global_step_100'):
        model=json.loads((ck/'actor/huggingface/config.json').read_text())
        assert model['num_hidden_layers']==36 and model['tie_word_embeddings']
        for i in range(8): assert (ck/f'actor/model_world_size_8_rank_{i}.pt').stat().st_size>0
    assert available>=155, f'insufficient free quota {available} GiB'
    actor.checkpoint.save_contents.remove('hf_model')
    cfg.trainer.experiment_name=f'{mode}_4b_s200_{out.name}'
    roll.trace.experiment_name=cfg.trainer.experiment_name
    meta.update(run_id=cfg.trainer.experiment_name,mode=mode,rule=PARAMS,ppo_spectrum=False,
                cumulative=True,train_stop_token_ids=[],native_eos=151643,free_gib=available,
                full_steps=list(range(160,201,10)) if available>=310 else [200],
                threshold_basis='grouped_ema',spectral_failure_policy='abort',
                initialization='S100 to S150 mean step times geometric sum',
                windows=[1,10,20,30,50],interval='ppo_step',solver='fp64_eigh')
    return cfg,meta


def main(mode):
    out=Path.cwd()
    props=[torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    verify_hardware(props,'formal','gsn20',socket.gethostname().split('.')[0],os.environ['SLURM_JOB_PARTITION'])
    cfg,meta=prepare(out,mode,free(out))
    OmegaConf.save(cfg,out/'resolved.yaml',resolve=True)
    meta.update(hardware=[p.name for p in props],torch=torch.__version__,cuda=torch.version.cuda,
                config_sha=sha(out/'resolved.yaml'))
    file=out/'filter_config.json'
    file.write_text(json.dumps(meta,indent=2))
    os.environ.update(DRIFT_FILTER_CONFIG=str(file),VERL_FILE_LOGGER_PATH=str(out/'metrics.jsonl'),
                      WANDB_DIR=str(out),TOKENIZERS_PARALLELISM='false')
    entry=runpy.run_path(str(out/'source/experiments/qwen3_4b_reproduction/run.py'))
    print('DASC_PREFLIGHT_PASS',meta,flush=True)
    entry['child'](str(out/'resolved.yaml'))
    def rows(key):
        return list(map(json.loads,(out/f'{key}.jsonl').read_text().splitlines()))
    assert len(json.loads((out/'restore_ranks.json').read_text()))==8
    assert json.loads((out/'restore_data.json').read_text())['first_batch_size']==256
    assert [r['update'] for r in rows('updates')]==list(range(2401,3201))
    for key in ('health','controller','im_end','controller_matrices'):
        assert [r['step'] for r in rows(key)]==list(range(151,201))
    for t in range(160,201,10):
        ck=out/f'checkpoints/global_step_{t}'
        assert (ck/'data.pt').stat().st_size>0
        for i in range(8):
            files=[f'{k}_world_size_8_rank_{i}.pt' for k in ('model','extra_state')]
            if t in meta['full_steps']: files.extend([f'optim_world_size_8_rank_{i}.pt',f'dasc_rank_{i}.pt'])
            assert all((ck/'actor'/f).stat().st_size>0 for f in files)
    meta.update(actual_updates=800,triggers=sum(r['applied'] for r in rows('controller')))
    (out/'completed.json').write_text(json.dumps(meta,indent=2))
    from . import figures


if __name__=='__main__': main(sys.argv[1])
