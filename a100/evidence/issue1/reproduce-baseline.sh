set -eu
python - <<'PY'
import torch
from a100.filters import Rule,Slice,filter_update
from a100.site import SOURCE
from safetensors import safe_open
p=SOURCE/"actor/huggingface/model.safetensors"
with safe_open(str(p),framework="pt") as hf:
 print("S150",p.stat().st_size,len(hf.keys()),hf.get_slice("model.embed_tokens.weight").get_shape(),hf.get_slice("model.embed_tokens.weight").get_dtype(),"lm_head.weight" in hf.keys())
u=torch.diag(torch.tensor([1.,.99,.001],dtype=torch.float64)).flatten()
for kind in ("vanilla","spectral_soft","scalar_matched"):
 try: filter_update(Slice(0,9,(3,3)),u,Rule(kind),update=2401)
 except ArithmeticError as exc: print("REPRODUCED",kind,exc)
 else: raise AssertionError(kind)
PY
