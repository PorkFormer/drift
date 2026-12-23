import torch,os,json
from guard267 import restrict
from pathlib import Path
from verl.utils.torch_functional import logprobs_from_logits,entropy_from_logits
import verl
assert str(Path(verl.__file__).resolve()).startswith(os.environ['VERL_ROOT']+'/')
from transformers import AutoTokenizer
assert len(AutoTokenizer.from_pretrained('/models/Qwen3-1.7B-Base'))==151669
torch.manual_seed(42)
for dtype in [torch.float32,torch.bfloat16]:
    x=torch.randn(12,151936,device='cuda',dtype=dtype)
    x[:,151669:]=20.
    labels=torch.tensor([0,1,20,42,150000,151643,151668,700,150,60,12,88],device='cuda')
    y=x[:,:151669].float().contiguous().requires_grad_(True)
    ref=y.log_softmax(-1).gather(1,labels[:,None]).flatten()
    ref.sum().backward()
    a=x.clone().requires_grad_(True)
    z=restrict(a*1.)
    entropy=entropy_from_logits(z)
    assert torch.isfinite(entropy).all()
    torch.testing.assert_close(entropy.float(),entropy_from_logits(y).float(),atol=.15,rtol=.01)
    p=logprobs_from_logits(z,labels,inplace_backward=True)
    p.sum().backward()
    torch.testing.assert_close(p.float(),ref,atol=.06,rtol=.005)
    torch.testing.assert_close(a.grad[:,:151669].float(),y.grad,atol=.005,rtol=.01)
    assert not a.grad[:,151669:].count_nonzero().item()
    print('verified',dtype,'logprob error',float((p.detach().float()-ref.detach()).abs().max()),flush=True)
