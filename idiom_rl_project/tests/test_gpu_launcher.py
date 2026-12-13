import importlib.metadata
import json
import subprocess
import sys
import types

def test_both_arms(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'modal',types.ModuleType('modal'))
    import verify_gpu as launcher
    monkeypatch.setattr(launcher,'PROJECT',str(tmp_path))
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'mock')
    dest=tmp_path/'eval_out'
    dest.mkdir()
    def fake(cmd,**kwargs):
        if '--model' not in cmd:return
        m=cmd[cmd.index('--model')+1]
        report=dict(model=m,n_items=651,seeds=[0,1,2],
                    per_seed={i:dict(judge_coverage=1,ima=dict(n=651)) for i in range(3)},
                    across_seeds=dict(ima=dict(mean=.6 if m.startswith('Qwen/') else .7)))
        (dest/(m.replace('/','_')+'.summary.json')).write_text(json.dumps(report))
    monkeypatch.setattr(subprocess,'run',fake)
    assert launcher.run_pair()['gain_pp']==10.0
