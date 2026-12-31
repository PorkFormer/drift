"""Aggregate matched offline panels. Run in an allocated compute job."""
import csv, json,sys
from pathlib import Path
import numpy as np
from a100.compare import protocol_files
from analysis.math_dapo import compute_score

root=Path(__file__).resolve().parents[1]
runs=root/'runs'
out=Path.cwd()
ids=[('Base',150,4110708),('Vanilla',170,4117563),('DASC',170,4160533),('V2-A',170,4137292),('Mask267',170,4146663),
     ('Vanilla',200,4117566),('DASC',200,4160532),('V2-A',200,4137294),('Mask267',200,4146665)]
baseline=runs/'4110708'
panel=json.loads((baseline/'panel.json').read_text())
protocol=protocol_files(baseline,json.loads((baseline/'evaluation.json').read_text()))
assert len(panel)==188 and len({p['question_id'] for p in panel})==188
metrics=['pass1','length','truncation','valid','continued','tail_tokens','unmapped']
values={}
summary=[]
qrows=[]
pairs=[]
for label,t,job in ids:
    path=runs/str(job)
    meta=json.loads((path/'evaluation.json').read_text())
    assert protocol_files(path,meta)==protocol
    assert meta['checkpoint'].endswith(f'global_step_{t}')
    assert (path/'panel.json').read_bytes()==(baseline/'panel.json').read_bytes()
    records=path/'generations/checkpoint'
    assert len(list(records.glob('*.json')))==752
    for dataset in ['MATH128','AIME60']:
        answers=[]
        for p in panel:
            if (dataset=='MATH128')!=(p['dataset']=='MATH500'):continue
            samples=[]
            for seed in p['seeds']:
                q=p['question_id']
                a=json.loads((records/f'{q}_{seed}.json').read_text())
                assert (a['question_id'],a['seed'],a['dataset'])==(q,seed,p['dataset'])
                tokens=a['token_ids']
                assert 0<len(tokens)==a['length']<=8192 and a['cap']==(len(tokens)==8192)
                score=compute_score(a['text'],p['ground_truth'])
                assert score['acc']==a['correct'] and score['pred']==a['pred']
                tail=len(tokens)-1-tokens.index(151645) if 151645 in tokens else 0
                samples.append([a['correct'],len(tokens),a['cap'],not a['invalid'],tail>0,tail,sum(i>=151669 for i in tokens)])
            assert len(samples)==4
            per_q=np.mean(samples,axis=0)
            answers.append(per_q)
            qrows.append(dict(model=label,step=t,dataset=dataset,question_id=q,**dict(zip(metrics,per_q))))
        x=np.asarray(answers)
        assert len(x)==(128 if dataset=='MATH128' else 60)
        values[label,t,dataset]=x
        summary.append(dict(model=label,step=t,dataset=dataset,job=job,n=len(x),correct=round(4*x[:,0].sum()),
                            tail_share=x[:,5].sum()/x[:,1].sum(),**dict(zip(metrics,x.mean(axis=0)))))
    print('verified',job,flush=True)

def write(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
write('summary.csv',summary)
write('by_question.csv',qrows)
for t,job in [(170,4160533),(200,4160532)]:
    for ref,rt in [('Vanilla',t),('Base',150),('V2-A',t),('Mask267',t)]:
        rng=np.random.default_rng(42)
        for dataset in ('MATH128','AIME60'):
            v=values['DASC',t,dataset]
            u=values[ref,rt,dataset]
            draw=rng.integers(0,len(u),size=(10000,len(u)))
            for i,k in enumerate(metrics):
                change=v[:,i]-u[:,i]
                lo,hi=np.quantile(change[draw].mean(1),[.025,.975])
                if ref in ('Vanilla','Base') and i<4:
                    file='paired_vs_'+('Vanilla' if ref=='Vanilla' else 'S150')+'.json'
                    r=json.loads((runs/str(job)/file).read_text())[dataset]['pass@1' if i==0 else k]
                    assert np.allclose([change.mean(),lo,hi],[r['delta'],*r['paired_95']])
                pairs.append(dict(step=t,baseline=ref,baseline_step=rt,dataset=dataset,metric=k,
                                  reference=u[:,i].mean(),dasc=v[:,i].mean(),delta=change.mean(),low=lo,high=hi))
write('paired.csv',pairs)
lines=['# Qwen3-4B DAPO 干预离线评测','',
       '每个模型使用完全相同的 188 道题和每题 4 个固定种子。MATH128 是从 MATH500 固定抽取的 128 题，AIME60 包含 2024、2025 两年各 30 题。每个端点生成 752 条。共同起点为 S150，DASC 两个端点本次新跑，其他结果复用已核验的历史生成。','',
       '从原始 FP32 分片合并 DASC 权重并逐张量核对，BF16 推理，温度 1，top_p 为 1，每条最多 8192 token，使用原生 EOS。逐条复核题号、种子、长度及原评分器结果。Pass@1 为每题 4 次正确率的题间平均。有效提取指评分器能提取答案，续写指在第一个 <|im_end|> 后仍有生成。','',
       '## 同题同种子结果','',
       '|题组|模型|步数|正确数|Pass@1|平均长度|截断率|有效提取|续写率|续写 token 占比|',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for d in ('MATH128','AIME60'):
    for r in summary:
        if r['dataset']==d:
            lines.append('|{dataset}|{model}|{step}|{correct}/'.format(**r)+str(4*r['n'])+'|{pass1:.2%}|{length:.0f}|{truncation:.2%}|{valid:.2%}|{continued:.2%}|{tail_share:.2%}|'.format(**r))
lines+=['','## DASC 相对同一步 Vanilla 的配对差值','',
        '以题目为单位做 10,000 次配对 bootstrap，种子 42。表中除长度以 token 为单位，其余均为百分点。括号为 95% 分位区间。区间只描述该面板上的问题抽样不确定性，未涵盖重复训练或多重比较。','',
        '|端点|题组|Pass@1|截断率|有效提取|续写率|平均长度|','|---|---|---:|---:|---:|---:|---:|']
for t in (170,200):
    for d in ('MATH128','AIME60'):
        v={r['metric']:r for r in pairs if r['baseline']=='Vanilla' and r['step']==t and r['dataset']==d}
        cells=[]
        for k in ('pass1','truncation','valid','continued','length'):
            m=1 if k=='length' else 100
            cells.append('{:+.2f} [{:+.2f}, {:+.2f}]'.format(*(v[k][f]*m for f in ('delta','low','high'))))
        lines.append(f'|S{t}|{d}|'+'|'.join(cells)+'|')
lines+=['','[总表](summary.csv) · [各对照及配对区间](paired.csv) · [逐题汇总](by_question.csv)']
(out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
print('REPORT_PASS',len(qrows),len(pairs))
