"""Modal eval: scripts/eval.py with vLLM on one H100 (a separate app so the SFT app does not build the vLLM image).

  modal run modal/eval_modal.py::evaluate --model /mnt/halo/checkpoints/sft1/merged --tag sft1_dev --data dev
  modal run modal/eval_modal.py::evaluate --model Qwen/Qwen3-4B-Instruct-2507 --tag base_dev --data dev
The judge here is an OpenRouter model (validation only; the competition rerun uses the keyless local judge).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

SUB = Path(__file__).resolve().parents[1]
VOL_PATH = "/mnt/halo"
PROJ = "/root/proj"
DATA_FILES = ["sft_train", "grpo_train", "dev", "test_unseen", "test_seen"]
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


def _dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "eval"):
        (Path(VOL_PATH) / sub).mkdir(parents=True, exist_ok=True)


app = modal.App("halo-idiom-eval")
judge_secret = modal.Secret.from_dict({"EVAL_JUDGE_API_KEY": os.environ.get("OPENROUTER_API_KEY", "")})

vllm_image = _with_project(
    modal.Image.debian_slim(python_version="3.12").pip_install("vllm", "sacrebleu", "pandas", "openpyxl")
    .env({"HF_HOME": f"{VOL_PATH}/hf", "PYTHONPATH": PROJ})
)


@app.function(image=vllm_image, gpu="H100", volumes={VOL_PATH: volume}, secrets=[hf_secret, judge_secret], timeout=3600)
def evaluate(model: str, tag: str, data: str = "dev", seeds: str = "0 1 2", limit: int = 0,
             judge_model: str = "deepseek/deepseek-v4.1-flash", origin: str = "") -> dict:
    """scripts/eval.py with vLLM. Judge: an OpenRouter model (validation only; the competition rerun uses the keyless local judge)."""
    _dirs()
    if "," in data:  # several datasets in one container: tags <tag>_<data>
        res = {}
        for d in data.split(","):
            res[d] = evaluate.local(model, f"{tag}_{d}", d, seeds, limit, judge_model, origin)
        return res
    data_path = f"{PROJ}/data/{data}.jsonl"
    if origin:  # e.g. human-translated rows only
        rows = [r for r in map(json.loads, open(data_path, encoding="utf-8")) if r["origin"] in origin.split(",")]
        data_path = f"/tmp/{data}_{origin.replace(',', '_')}.jsonl"
        Path(data_path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    out = f"{VOL_PATH}/eval/{tag}"
    cmd = ["python", f"{PROJ}/scripts/eval.py", "--model", model, "--data", data_path, "--seeds", *seeds.split(),
           "--out", out, "--judge-base-url", "https://openrouter.ai/api/v1", "--judge-model", judge_model, "--max-tokens", "128"]
    if limit:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, check=True, cwd=PROJ)
    volume.commit()
    summary = next(Path(out).glob("*.summary.json"))
    return json.loads(summary.read_text())["across_seeds"]


