import json
from pathlib import Path
import pytest
import retention
from scripts.local_train import config

def test_retention():
    items=list(retention.cases())
    assert len(items)==len(set(q for _,q,_ in items))==125
    good=[json.dumps(a) if k=='tools' else a for k,q,a in items]
    summary=retention.summarize([good,['']*len(good)])['summary']
    assert len(summary)==5
    assert all(v==dict(n=25,base=25,grpo=0,losses=25,gains=0) for v in summary.values())
    with pytest.raises(ValueError):retention.summarize([good,good[:-1]])
    assert not retention.correct('tools','<tool_call>{}</tool_call><tool_call>{}</tool_call>',{})
    assert retention.correct('tools','<tool_call>{"name":"weather"}</tool_call>',{'name':'weather'})

def test_local_recipes(tmp_path):
    root=Path.cwd()
    rules=config(root,tmp_path,'grpo','rules',seed=15)
    assert rules['seed']==15 and [x['source'] for x in rules['rewards']]==['environment']
    local=config(root,tmp_path,'grpo','local','test-model')
    judge=next(r for r in local['rewards'] if r['source']=='judge')
    assert judge['model']=='test-model' and judge['base_url']=='http://127.0.0.1:8001/v1'
    assert 'openrouter' not in json.dumps(local).lower()
    assert config(root,tmp_path,'sft','local')['seed']==13
    assert local['model_name_or_path']==str(tmp_path/'sft/merged')
