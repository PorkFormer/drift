#!/bin/bash
# Check the frozen code against archived Vanilla measurements. No new policy samples.
set -euo pipefail
node=$(hostname -s)
[[ $node != th-hpc4-ln[01] && -n ${SLURM_JOB_ID:-} ]]
cd "$SLURM_SUBMIT_DIR"
export DRIFT_ROOT=$PWD
stage=$(realpath "$1")
mkdir "runs/$SLURM_JOB_ID"
cd "runs/$SLURM_JOB_ID"
ln -s "$stage" source
export PYTHONPATH="$stage" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
export APPTAINERENV_PYTHONPATH="$stage" APPTAINERENV_DRIFT_ROOT="$DRIFT_ROOT"
/fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 "$HOME/rlvr/images/verl-vllm018-dev1.sif" python -u - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from a100.dasc.launch import SOURCE
from a100.dasc.shards import initialize,name
from a100.dasc.core import stats
from a100.dasc.aggregate import aggregate
from a100.site import ROOT
root=ROOT/'analysis/dapo4_spectrum/results'
m=pd.read_csv(root/'matrices.csv')
d=pd.read_csv(root/'training.csv')
ref=pd.read_csv(root/'joint.csv')
k=(35,'k')
x=torch.cat([torch.load(SOURCE/f'actor/model_world_size_8_rank_{i}.pt',mmap=True,map_location='cpu',
          weights_only=False)[name(*k)].to_local() for i in range(8)])
h=initialize({k:x},.95,50)[k]
a=stats(h)[0]
row=m.query("branch=='original' and width==50 and step==150 and layer==35 and proj=='k'").iloc[0]
assert abs(a['top1']-row.top1)<1.e-6
assert abs(a['energy']/row.energy-((1-.95**50)/2.5)**2)<1.e-6
print('EMA_INIT_PASS',a['top1'],row.top1)
keys=['width','step']
def select(frame):
    return frame[(frame.branch=='replay')&frame.width.isin([10,20,30,50])].sort_values(keys).reset_index(drop=True)
_,g,j,_=aggregate(select(m).drop(columns=['previous','Z','log_change','delta']),d,Path.cwd())
cols='First Middle Late Last3 R M up count3 rank1_cos fro_cos left_overlap8 right_overlap8 K3 K5 pr R_PR D_PR EH reward entropy grad truncation'.split()
assert len(j)==13
np.testing.assert_allclose(select(j)[cols],select(ref)[cols],rtol=1.e-6,atol=1.e-8,equal_nan=True)
print('VANILLA_REPLAY_PASS',len(j),len(cols))
PY
