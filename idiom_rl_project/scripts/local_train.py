"""Generate local Halo configs and merge adapters. Called by retrain_local.sh."""
import argparse
from pathlib import Path
import yaml

def config(root, out, stage, variant, judge=None, seed=13):
    sft=stage=='sft'
    name='sft_qwen3_4b_idiom_lora' if sft else 'grpo_env_qwen3_4b_idiom'
    cfg=yaml.safe_load((root/'configs'/f'{name}.yaml').read_text())
    cfg.update(dataset=[str(root/'data'/f'{stage}_train.jsonl')],output_dir=str(out/stage),report_to='none')
    if not sft:
        cfg.update(model_name_or_path=str(out/'sft/merged'),seed=seed,
                   rollout_server_url='http://127.0.0.1:8000',rollout_connection_timeout=600)
        if variant=='rules':
            cfg['rewards']=[r for r in cfg['rewards'] if r['source']=='environment']
        elif variant=='local' and judge:
            term=next(r for r in cfg['rewards'] if r['source']=='judge')
            term.update(model=judge,base_url='http://127.0.0.1:8001/v1',api_key_env='HALO_LOCAL_KEY')
            term.pop('reasoning_effort',None)
        else:
            raise ValueError('Choose rules or supply a local judge model')
    return cfg

def merge(cfg):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    base=cfg['model_name_or_path']
    root=Path(cfg['output_dir'])
    adapters=[root]+sorted(root.glob('checkpoint-[0-9]*'),key=lambda p:int(p.name.split('-')[-1]),reverse=True)
    adapter=next((x for x in adapters if (x/'adapter_config.json').is_file()),None)
    if adapter is None: raise FileNotFoundError(f'No trained adapter under {root}')
    model=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.bfloat16)
    merged=PeftModel.from_pretrained(model,str(adapter)).merge_and_unload()
    merged.save_pretrained(root/'merged',safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(root/'merged')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['prepare','merge'])
    ap.add_argument('stage',choices=['sft','grpo'])
    ap.add_argument('variant',choices=['local','rules'])
    ap.add_argument('--judge')
    ap.add_argument('--seed',type=int,choices=[13,14,15],default=13)
    args=ap.parse_args()
    out=Path('/run-idiom')
    path=out/(args.stage+'.yaml')
    if args.action=='prepare':
        cfg=config(Path('/project'),out,args.stage,args.variant,args.judge,args.seed)
        path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    else:merge(yaml.safe_load(path.read_text()))
