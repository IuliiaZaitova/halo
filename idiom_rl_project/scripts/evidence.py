"""Reconstruct paired comparisons from archived outputs. Run in submission/."""
import json, hashlib, re, unicodedata
from pathlib import Path
import numpy as np

def read(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]

def norm(s):
    return re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',s).casefold()).strip()

def check(ok,why):
    if not ok: raise ValueError(why)

def compare(delta,groups):
    names,index=np.unique(groups,return_inverse=True)
    total=np.bincount(index,weights=delta)
    size=np.bincount(index)
    draw=np.random.default_rng(42).integers(len(names),size=(10000,len(names)))
    ratios=total[draw].sum(1)/size[draw].sum(1)
    return [round(100*x,3) for x in (delta.mean(),*np.quantile(ratios,[.025,.975]),(total/size).mean())]

def main():
    out=Path('evidence')
    out.mkdir(exist_ok=True)
    files={}
    def track(p):
        p=Path(p)
        files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        return p
    meta={x['id']:x for x in read(track('data/items.jsonl'))}
    split={}; lineage={}
    for name in ['sft_train','grpo_train','dev','test_seen','test_unseen']:
        split[name]=read(track('data/'+name+'.jsonl'))
        for x in split[name]:
            i=x['id']; m=meta[i]
            check(i not in lineage and m['idiom']==x['idiom'],i)
            src=x['prompt'][1]['content'].split('\n',1)[1] if name=='sft_train' else x['source']
            check(src==m['de'],i)
            lineage[i]=dict(id=i,split=name,**{k:m.get(k) for k in ('group','attribution','license','source','generated_with')})
    train=split['sft_train']+split['grpo_train']
    def keys(arr,key): return {key(meta[x['id']]) for x in arr}
    for a,b in [(train,split['dev']+split['test_unseen']),(split['dev'],split['test_unseen'])]:
        check(not keys(a,lambda m:m['group']) & keys(b,lambda m:m['group']),'group overlap')
    overlap=keys(train,lambda m:norm(m['de'])) & keys(split['test_unseen'],lambda m:norm(m['de']))
    check(not overlap,'normalized train/unseen overlap')
    Path('data/provenance.jsonl').write_text(''.join(json.dumps(m,ensure_ascii=False)+'\n' for m in lineage.values()))
    runs=['base','sft1','abl_ref','abl_ref_s14','abl_ref_s15','grpo1','grpo1_s14','grpo1_s15']
    stats={}; examples=[]
    for ds,rows in ((k,v) for k,v in split.items() if k.startswith('test')):
        groups=np.array([meta[x['id']]['group'] for x in rows])
        natural=np.array([x['origin'] in ('tatoeba','wiktionary') for x in rows])
        labels=[]; outputs=[]
        for run in runs:
            root=Path('eval_runs/test/T_'+run+'_'+ds)
            labs=[]; hyps=[]
            for seed in range(3):
                f,=root.glob(f'*.seed{seed}.jsonl')
                batch=read(track(f))
                check(len(batch)==len(rows) and all(z['source']==x['source'] and z['reference']==x['answer'] for z,x in zip(batch,rows)),f)
                hyps.append([z['hyp'] for z in batch])
                labs.append([json.loads(track(root/f'rejudge_{j}.seed{seed}.json').read_text()) for j in ('gemma','gptoss')]+[[z['judge_label'] for z in batch]])
            labels.append(labs); outputs.append(hyps)
        L=np.array(labels,dtype=object)
        check(L.shape==(8,3,3,len(rows)) and set(L.flatten())<={'figurative','paraphrase','wrong','literal',None},ds)
        ok=np.isin(L,['figurative','paraphrase'])
        for j,judge in enumerate(['Gemma','GPT-OSS','DeepSeek','Majority']):
            votes=ok[:,:,j] if j<3 else ok.sum(2)>=2
            valid=L[:,:,j]!=None if j<3 else (L!=None).all(2)
            for subset,mask in [('all',np.ones_like(natural)),('natural',natural),('synthetic',~natural)]:
                keep=mask & valid.all((0,1))
                p=votes[:,:,keep].mean(1)
                result=dict(n=int(keep.sum()),groups=len(set(groups[keep])),excluded=int((mask&~keep).sum()),
                            accuracy=dict(zip(runs,(100*p.mean(1)).round(3).tolist())))
                for key,delta in {'main-base':p[5]-p[0],'main-sft':p[5]-p[1],'main-rule':p[5]-p[2],
                                  'pooled-base':p[5:].mean(0)-p[0],'pooled-rule':p[5:].mean(0)-p[2:5].mean(0)}.items():
                    result[key]=compare(delta,groups[keep])
                if j==0:
                    result['literal']=(100*(L[:,:,0,keep]=='literal').mean((1,2))).round(3).tolist()
                    result['wrong']=(100*(L[:,:,0,keep]=='wrong').mean((1,2))).round(3).tolist()
                    result['rescues_losses_ties']=[int((np.sign(p[5]-p[0])==k).sum()) for k in (1,-1,0)]
                stats['/'.join((ds,judge,subset))]=result
        if ds=='test_unseen':
            for i,x in enumerate(rows):
                examples.append([x['id'],x['idiom'],x['source'],x['answer'],x['origin'],[[[outputs[r][s][i],*L[r,s,:,i]] for r in (0,1,2,5)] for s in range(3)],meta[x['id']].get('attribution')])
    (out/'comparisons.json').write_text(json.dumps(stats,indent=2))
    (out/'inputs.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(files.items())))
    md=['# Paired results on fixed checkpoints','','All values are percentages or percentage-point differences. Intervals resample whole variant groups 10,000 times, weighting sentences equally. Macro gives each group equal weight. Complete cases across eight runs and three draws per judge. Majority requires all judges. Main is grpo1. Pooled averages training seeds 13–15.','','| Split / judge / subset | Items | Groups | Base | Main | Main − base [95%] | Macro Δ | Pooled − base [95%] |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in stats.items():
        def ci(t):
            d,l,h,_=v[t]
            return f'{d:+.2f} [{l:+.2f}, {h:+.2f}]'
        a=v['accuracy']
        md.append(f"| {k} | {v['n']} | {v['groups']} | {a['base']:.2f} | {a['grpo1']:.2f} | {ci('main-base')} | {v['main-base'][3]:+.2f} | {ci('pooled-base')} |")
    (out/'RESULTS.md').write_text('\n'.join(md)+'\n')
    template=Path('scripts/explorer.html').read_text()
    (out/'index.html').write_text(template.replace('DATA_HERE',json.dumps(examples,ensure_ascii=False).replace('<',r'\u003c')))
if __name__=='__main__': main()
