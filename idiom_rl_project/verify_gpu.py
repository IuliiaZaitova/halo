# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["modal==1.7.0"]
# ///
"""Run with uv run verify_gpu.py. Only the Modal client requires credentials."""
from pathlib import Path
import json
import modal

ROOT = Path(__file__).resolve().parent
PROJECT = '/root/idiom_check'
IMAGE = 'public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0'
MODELS = ['Qwen/Qwen3-4B-Instruct-2507', 'izaitova/Qwen3-4B-Instruct-2507-idiom-grpo']

def run_pair():
    import subprocess, sys, time, importlib.metadata
    project = Path(PROJECT)
    def call(args):
        subprocess.run([sys.executable,*args], cwd=project, check=True)
    subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv'],check=True)
    start = time.monotonic()
    call(['scripts/restore.py','izaitova/halo-idiom-de-en'])
    result = {'image':IMAGE, 'vllm':importlib.metadata.version('vllm'),
              'restore_seconds':round(time.monotonic()-start,2),'runs':[]}
    for model in MODELS:
        begin = time.monotonic()
        call(['scripts/eval.py','--model',model,'--data','data/test_unseen.jsonl',
              '--seeds','0','1','2','--temperature','0.7','--max-tokens','128'])
        path = project/'eval_out'/(model.replace('/','_')+'.summary.json')
        report = json.loads(path.read_text())
        if (report['model']!=model or report['n_items']!=651 or report['seeds']!=[0,1,2]
            or len(report['per_seed'])!=3 or any(v['judge_coverage']!=1 or v['ima']['n']!=651
                                               for v in report['per_seed'].values())):
            raise RuntimeError('Incomplete evaluation: '+model)
        report['seconds']=round(time.monotonic()-begin,2)
        result['runs'].append(report)
        print('Completed',model,report['seconds'],report['across_seeds']['ima'],flush=True)
    base,trained=[r['across_seeds']['ima']['mean'] for r in result['runs']]
    result['gain_pp']=round(100*(trained-base),3)
    return result

def main():
    app=modal.App('halo-idiom-public-check')
    image=(modal.Image.from_registry(IMAGE).entrypoint([])
           .env({'HF_HOME':'/tmp/halo-public-hf','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1',
                 'VLLM_WORKER_MULTIPROC_METHOD':'spawn','PYTHONPATH':PROJECT})
           .add_local_dir(ROOT/'idiom_rl',PROJECT+'/idiom_rl',ignore=['__pycache__','*.pyc']))
    for name in ['scripts/eval.py','scripts/restore.py','splits.sha256']:
        image=image.add_local_file(ROOT/name,PROJECT+'/'+name)
    check=app.function(image=image,gpu='H100',timeout=3600,retries=0,
                       max_containers=1,serialized=True)(run_pair)
    with modal.enable_output(),app.run():
        result=check.remote()
    Path('halo-gpu.json').write_text(json.dumps(result,indent=2)+'\n')
    print('GPU verification complete. Saved halo-gpu.json. Gain in points:',result['gain_pp'])

if __name__=='__main__':
    main()
