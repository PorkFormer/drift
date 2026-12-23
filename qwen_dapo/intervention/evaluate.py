import os,sys,random,json,time
from pathlib import Path
from transformers import AutoTokenizer
import pyarrow.parquet as pq
s=320
mode=sys.argv[1]
path=str(Path('../checkpoints/global_step_320/actor/huggingface').resolve())
tok=AutoTokenizer.from_pretrained('/models/Qwen3-1.7B-Base')
assert tok.eos_token_id==151643
assert len(tok)==151669
panel=json.load(open('../code/panel.json'))
assert len(panel)==24
for row in panel:
    assert tok.apply_chat_template(row['prompt'],add_generation_prompt=True,return_dict=False)==row['prompt_token_ids']
from vllm.v1.sample.sampler import Sampler
original=Sampler.forward
calls=0
def masked(self, logits, *args, **kwargs):
    global calls
    assert logits.shape[-1]==151936,logits.shape
    logits[...,151669:151936].fill_(float('-inf'))
    calls+=1
    return original(self,logits,*args,**kwargs)
if mode=='masked':Sampler.forward=masked
print('start',s,flush=True)
from vllm import LLM, SamplingParams
engine=LLM(model=path,tokenizer='/models/Qwen3-1.7B-Base',dtype='bfloat16',max_model_len=9216,max_num_seqs=96,max_num_batched_tokens=8192,gpu_memory_utilization=.78,enable_prefix_caching=True,generation_config='vllm',enforce_eager=True,seed=42)
requests=[];params=[];tags=[]
for i,r in enumerate(panel):
    for j in range(4):
        seed=42+4*i+j
        tags.append((i,j,seed))
        requests.append(dict(prompt_token_ids=r['prompt_token_ids']))
        params.append(SamplingParams(temperature=0 if j==0 else 1,top_p=1,top_k=-1,max_tokens=8192,seed=seed,detokenize=False))
calls=0
out=engine.generate(requests,params)
print("sampler calls",calls,flush=True)
assert len(out)==96 and (mode=='raw' or calls>=max(len(r.outputs[0].token_ids) for r in out))
assert mode=="raw" or all(max(r.outputs[0].token_ids)<151669 for r in out)
with open(mode+'.jsonl','w') as f:
    for (i,j,seed),resp in zip(tags,out):
        x=resp.outputs[0]
        ids=list(x.token_ids)
        f.write(json.dumps(dict(step=s,q=i,j=j,seed=seed,finish=x.finish_reason,ids=ids,text=tok.decode(ids,skip_special_tokens=False)),ensure_ascii=False)+'\n')
print('done',s,flush=True)
