"""Screen each unseen German sentence against both training splits."""
from evidence import read,norm,compare
import numpy as np
from pathlib import Path
import json
from collections import defaultdict

def grams(s):
    s=norm(s)
    return {s[i:i+4] for i in range(len(s)-3)} or {s}

def main():
    m={x['id']:x for x in read('data/items.jsonl')}
    index=defaultdict(list)
    sizes={}
    for x in read('data/sft_train.jsonl')+read('data/grpo_train.jsonl'):
        g=grams(m[x['id']]['de'])
        sizes[x['id']]=len(g)
        for t in g:index[t].append(x['id'])
    pairs=[]
    for x in read('data/test_unseen.jsonl'):
        g=grams(x['source'])
        hits=defaultdict(int)
        for t in g:
            for i in index[t]:hits[i]+=1
        score,i=max(((n/(sizes[i]+len(g)-n),i) for i,n in hits.items()),default=(0,None))
        pairs.append(dict(test=x['id'],train=i,jaccard=round(score,6),source=x['source'],nearest=m[i]['de'] if i else ''))
    pairs.sort(key=lambda x:-x['jaccard'])
    Path('evidence/nearest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in pairs))
    rows=read('data/test_unseen.jsonl')
    def score(run):
        folder=Path(f'eval_runs/test/T_{run}_test_unseen')
        labs=[json.loads((folder/f'rejudge_gemma.seed{i}.json').read_text()) for i in range(3)]
        return np.isin(labs,['figurative','paraphrase']).mean(0)
    delta=score('grpo1')-score('base')
    groups=np.array([m[r['id']]['group'] for r in rows])
    summary={}
    for n in [0,33,66,131]:
        drop={p['test'] for p in pairs[:n]}
        keep=np.array([r['id'] not in drop for r in rows])
        summary[str(n)]=compare(delta[keep],groups[keep])
    Path('evidence/sensitivity.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':main()
