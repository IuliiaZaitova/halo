"""Offline diagnostic on retention-results.json. Keeps exploratory arithmetic checks separate from strict scoring."""
from pathlib import Path
import json, re, sys
from collections import Counter
import retention

def audit(report, export=None):
    rows = report['items']
    tasks = list(retention.cases())
    if report['models'] != retention.MODELS or len(rows) != len(tasks):
        raise ValueError('Different model pair or prompt count')
    for i, (row, task) in enumerate(zip(rows, tasks)):
        if (row['category'],row['prompt'],row['answer']) != task:
            raise ValueError(f'Prompt or key mismatch at row {i}')
    rebuilt = retention.summarize([[r[m] for r in rows] for m in ['base','grpo']])
    if rebuilt['summary'] != report['summary']:
        raise ValueError('Reported scores disagree with saved outputs')
    if any((r['base_ok'],r['grpo_ok']) != (b['base_ok'],b['grpo_ok'])
           for r,b in zip(rows,rebuilt['items'])):
        raise ValueError('Saved item flags disagree with recomputed scores')
    numbers = []
    for i,r in enumerate(rows):
        if r['category'] != 'math':
            continue
        item = {'row': i, 'expected': int(r['answer'])}
        for m in ['base','grpo']:
            t = r[m].strip()
            end = re.search(r'(?<![\d.])([+-]?\d+)[\s*.$}]*\Z',t)
            item[m] = int(end[1]) if end else None
            item[m+'_bare'] = bool(re.fullmatch(r'[+-]?[0-9]+',t))
        numbers.append(item)
    if export:
        Path(export).write_text(json.dumps(numbers,indent=2)+'\n')
    for arm in ['base','grpo']:
        print(arm,'final number correct',sum(x[arm]==x['expected'] for x in numbers))
        print('Mismatches',[x for x in numbers if x[arm]!=x['expected']])
        counts=Counter()
        for r in rows:
            if r['category']!='math':continue
            t=r[arm].strip()
            if t==r['answer']:counts['exact']+=1
            elif re.fullmatch(r'[+-]?[0-9]+',t):
                counts['integer but different string']+=1
            else:
                counts['no bare integer']+=1
        print(arm, dict(counts))
    for r in rows:
        if r['category']=='instructions' and r['base_ok'] and not r['grpo_ok']:
            print('Instruction regression:',json.dumps([r['prompt'],r['base'],r['grpo']],ensure_ascii=False))
    return rebuilt['summary']

if __name__=='__main__':
    source = Path(sys.argv[1] if len(sys.argv)>1 else 'retention-results.json')
    summary=audit(json.loads(source.read_text()), *sys.argv[2:])
    saved=json.loads((Path(__file__).parent/'evidence/retention.json').read_text())
    print('Matches published summary:',summary==saved)
