import json,sys,subprocess
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import eval as ev
from scripts.evidence import compare,norm
import numpy as np

def test_full_eval_fake_engines(tmp_path,monkeypatch):
    (tmp_path/'vllm.py').write_text("""
from types import SimpleNamespace as S
class SamplingParams:
    def __init__(self,**kw):self.kw=kw
class LLM:
    def __init__(self,**kw):self.model=kw['model']
    def chat(self,msgs,params):
        text = 'sample '+str(params.kw['seed']) if self.model=='toy' else '{"label":"paraphrase"}'
        return [S(outputs=[S(text=text)]) for _ in msgs]
""")
    monkeypatch.setenv('PYTHONPATH',str(tmp_path))
    monkeypatch.delenv('EVAL_JUDGE_BASE_URL',raising=False)
    data = tmp_path/'sample.jsonl'
    data.write_text(''.join(json.dumps(dict(source=t, prompt=t, answer='example', idiom='test'))+'\n'
                            for t in ['Beispiel eins', 'Beispiel zwei']))
    subprocess.run([sys.executable,'scripts/eval.py','--data',str(data),'--model','toy','--limit','2','--out',str(tmp_path)],check=True)
    s=json.loads((tmp_path/'toy.summary.json').read_text())
    assert s['max_tokens']==128 and s['across_seeds']['ima']['mean']==1
    assert [b[0] for b in json.loads((tmp_path/'toy.generated.json').read_text())]==['sample 0','sample 1','sample 2']

def test_coverage():
    with pytest.raises(ValueError,match='Incomplete'):
        ev.score(SimpleNamespace(no_judge=False),[{}],['x'],[None])
    with pytest.raises(ValueError,match='misaligned'):
        ev.score(SimpleNamespace(no_judge=False),[{}],[],[])

def test_skip_endpoint():
    assert ev.judge_labels(SimpleNamespace(no_judge=True),[{}],['x'])==[None]

def test_weighting():
    d,l,h,macro=compare(np.array([1.,1.,-1.]),['a','a','b'])
    assert d==33.333 and macro==0 and l==-100 and h==100
    assert norm('Straße!')==norm('STRASSE')
