"""Modal launch scripts for the idiom project: LoRA SFT with Halo 1.3.0 on one H100, merge, and a vLLM eval.

Nothing is pushed to the Hugging Face Hub: checkpoints go to the Modal Volume `halo-runs` (v2). HF_TOKEN and the
judge key are read from the LOCAL environment at launch (modal.Secret.from_local_environ / from_dict), so no Modal secret
has to be created and no key is written to a file.

Setup once:   pip install modal && modal setup        (or export MODAL_TOKEN_ID / MODAL_TOKEN_SECRET)
              export HF_TOKEN=...                      (model download only)
Smoke SFT:    modal run modal/halo_modal.py::sft --run smoke --max-steps 10
Full SFT:     modal run modal/halo_modal.py::sft --run sft1 --epochs 2
Eval:         modal run modal/eval_modal.py::evaluate --model /mnt/halo/checkpoints/sft1/merged --tag sft1_dev --data dev
Base eval:    modal run modal/eval_modal.py::evaluate --model Qwen/Qwen3-4B-Instruct-2507 --tag base_dev --data dev
Fetch:        modal volume get halo-runs eval/sft1_dev ./eval_out/sft1_dev
GPU use is capped by the timeouts below (smoke 0.5 h, SFT 2 h, eval 1 h per call, one H100 each).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

SUB = Path(__file__).resolve().parents[1]
TAG = "1.3.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
VOL_PATH = "/mnt/halo"
PROJ = "/root/proj"
DATA_FILES = ["sft_train", "grpo_train", "dev", "test_unseen", "test_seen"]

app = modal.App("halo-idiom-rl")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


def _with_project(image: modal.Image) -> modal.Image:
    for name in DATA_FILES:
        f = SUB / "data" / f"{name}.jsonl"
        if f.exists():
            image = image.add_local_file(f, f"{PROJ}/data/{f.name}")
    for d in ("idiom_rl", "scripts", "configs"):
        image = image.add_local_dir(SUB / d, f"{PROJ}/{d}", ignore=["__pycache__", "*.pyc"])
    return image


env = {"PYTHONPATH": f"/workspace:{PROJ}", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "HF_HOME": f"{VOL_PATH}/hf", "HF_DATASETS_CACHE": f"{VOL_PATH}/hf/datasets", "TMPDIR": f"{VOL_PATH}/tmp",
       "HALO_DATA_ROOT": VOL_PATH}

train_image = _with_project(
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{TAG}").entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(env)
)
def _dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "eval"):
        (Path(VOL_PATH) / sub).mkdir(parents=True, exist_ok=True)


@app.function(image=train_image, gpu="H100", volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=2 * 3600)
def sft(run: str = "sft1", max_steps: int = -1, epochs: float = 2.0, lr: float = 1e-4, merge: bool = True) -> dict:
    """LoRA SFT on data/sft_train.jsonl; merges the adapter into <out>/merged so vLLM can load it."""
    import yaml

    _dirs()
    out = f"{VOL_PATH}/checkpoints/{run}"
    if Path(out).exists() and any(Path(out).iterdir()):
        raise SystemExit("Pick a new SFT run name")
    cfg = yaml.safe_load(Path(f"{PROJ}/configs/sft_qwen3_4b_idiom_lora.yaml").read_text())
    cfg["dataset"] = [f"{PROJ}/data/sft_train.jsonl"]
    cfg["output_dir"] = out
    cfg["report_to"] = "none"
    cfg["num_train_epochs"] = epochs
    cfg["learning_rate"] = lr
    if max_steps > 0:
        cfg["max_steps"] = max_steps
        cfg["eval_steps"] = max(1, max_steps // 2)
        cfg["save_steps"] = max_steps
    cfg_path = "/tmp/sft_run.yaml"
    Path(cfg_path).write_text(yaml.safe_dump(cfg))
    subprocess.run(["python", "scripts/training/sft.py", cfg_path], cwd="/workspace", check=True)
    volume.commit()
    info = {"run": run, "output_dir": out, "files": sorted(p.name for p in Path(out).iterdir())}
    if merge:
        info["merged"] = _merge(out)
        volume.commit()
    print(json.dumps(info))
    return info


def _merge(out: str) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = Path(out)
    cands = [root] + sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    adapter = next((p for p in cands if (p / "adapter_config.json").exists()), None)
    if adapter is None:
        raise SystemExit(f"no adapter_config.json under {out}: {sorted(p.name for p in root.iterdir())}")
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    dest = root / "merged"
    merged.save_pretrained(dest, safe_serialization=True)
    AutoTokenizer.from_pretrained(MODEL).save_pretrained(dest)
    return str(dest)


@app.local_entrypoint()
def main(run: str = "smoke", max_steps: int = 10) -> None:
    print(sft.remote(run=run, max_steps=max_steps))
