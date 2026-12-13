"""Async GRPO (environment + judge reward) on Modal: one container, 2x H100, trainer on GPU 0, vLLM server on GPU 1.

Halo ships its trainer and its patched vLLM rollout server as two images. Two Modal containers linked over i6pn
did not work (Modal placed them in different clusters, so no route), so this builds one image: Halo's trainer image
plus the patched vLLM site-packages copied from Halo's vLLM image (COPY --from) into an isolated venv. The server runs
from that venv (its own torch/transformers/NCCL, Halo patches via /opt/vllm_patches sitecustomize); the trainer runs
on the image's system python. Weight sync is Halo's NCCL push over localhost.

  modal run modal/grpo_modal.py::grpo --run grpo_smoke --max-steps 10
  modal run modal/grpo_modal.py::grpo --run grpo1 --max-steps 200
  modal run modal/grpo_modal.py::grpo --run grpo_abl_ref --max-steps 200 --ablation reference_only
Outputs: /mnt/halo/checkpoints/<run>/ (adapter checkpoints, completions/*.parquet, merged/, train.log, server.log, audit.json).
Keys: OPENROUTER_API_KEY (judge) and HF_TOKEN are read from the local environment at launch; nothing goes to the Hub.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

SUB = Path(__file__).resolve().parents[1]
TAG = "1.3.0"
VOL_PATH = "/mnt/halo"
PROJ = "/root/proj"
BASE_SFT = f"{VOL_PATH}/checkpoints/sft1/merged"
DATA_FILES = ["grpo_train", "dev"]

app = modal.App("halo-idiom-grpo")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
keys = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", ""),
                               "OPENROUTER_API_KEY": os.environ.get("OPENROUTER_API_KEY", "")})


def _with_project(image: modal.Image) -> modal.Image:
    for name in DATA_FILES:
        f = SUB / "data" / f"{name}.jsonl"
        if f.exists():
            image = image.add_local_file(f, f"{PROJ}/data/{f.name}")
    for d in ("idiom_rl", "scripts", "configs"):
        image = image.add_local_dir(SUB / d, f"{PROJ}/{d}", ignore=["__pycache__", "*.pyc"])
    return image


VLLM_IMG = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{TAG}"
VENV = "/opt/vllm_venv"
VSITE = f"{VENV}/lib/python3.12/site-packages"
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_DEBUG": "WARN"}

image = _with_project(
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{TAG}").entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' matplotlib",
                  f"python3 -m venv --without-pip {VENV} || (pip install uv && uv venv -p /usr/bin/python3 {VENV})")
    .dockerfile_commands([f"COPY --from={VLLM_IMG} /usr/local/lib/python3.12/dist-packages {VSITE}",
                          f"COPY --from={VLLM_IMG} /usr/local/bin/vllm {VENV}/bin/vllm-orig",
                          f"COPY --from={VLLM_IMG} /opt/vllm_patches /opt/vllm_patches",
                          f"COPY --from={VLLM_IMG} /opt/nccl_compat /opt/nccl_compat"])
    .run_commands(f"env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat {VENV}/bin/python -c "
                  "'import sys, torch, vllm; assert not any(\"/usr/local/lib/python3.12\" in p for p in sys.path); print(vllm.__version__, torch.__version__)'")
    .env({"PYTHONPATH": f"/workspace:{PROJ}", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{VOL_PATH}/hf",
          "HF_DATASETS_CACHE": f"{VOL_PATH}/hf/datasets", "TMPDIR": "/tmp/halo", "HALO_DATA_ROOT": "/tmp/halo", **NCCL_ENV})
)


def _server_env() -> dict:
    """The vLLM image's environment, on the isolated venv (no trainer torch on sys.path or LD_LIBRARY_PATH)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH", "PYTORCH_CUDA_ALLOC_CONF")}
    env.update({"PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat", "LD_LIBRARY_PATH": "/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
                "PATH": f"{VENV}/bin:" + os.environ.get("PATH", ""), "VIRTUAL_ENV": VENV,
                "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_SERVER_DEV_MODE": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
                "VLLM_NCCL_SO_PATH": f"{VSITE}/nvidia/nccl/lib/libnccl.so.2", "CUDA_VISIBLE_DEVICES": "1",
                "TMPDIR": "/tmp"})
    return env


def _start_server(model: str, out: str, max_model_len: int = 2048) -> subprocess.Popen:
    cmd = [f"{VENV}/bin/python", f"{VENV}/bin/vllm-orig", "serve", model, "--host", "127.0.0.1", "--port", "8000",
           "--gpu-memory-utilization", "0.85", "--dtype", "auto", "--max-model-len", str(max_model_len),
           "--weight-transfer-config", '{"backend": "nccl"}', "--return-tokens-as-token-ids",
           "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching", "--moe-backend", "triton"]
    log = open(f"{out}/server.log", "w")
    return subprocess.Popen(cmd, env=_server_env(), stdout=log, stderr=subprocess.STDOUT)


def _wait_health(url: str, proc: subprocess.Popen, out: str, timeout: int = 900) -> None:
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            print(Path(f"{out}/server.log").read_text()[-6000:], flush=True)
            raise SystemExit(f"vLLM server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            if int(time.time() - t0) % 120 < 10:
                print(f"health check {url}: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(10)
    raise TimeoutError(f"rollout server not healthy after {timeout}s")


def _audit_loop(out: str, tdir: str, every_s: int, stop: threading.Event) -> None:
    while not stop.wait(every_s):
        subprocess.run(["python", f"{PROJ}/scripts/audit_completions.py", f"{tdir}/completions", "--out", f"{out}/audit.json",
                        "--data", f"{PROJ}/data/grpo_train.jsonl", "--quiet"])
        try:
            volume.commit()
        except Exception as exc:  # noqa: BLE001
            print("volume commit failed:", exc)


def _merge(out: str, base: str) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = Path(out)
    cands = [root] + sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    adapter = next((p for p in cands if (p / "adapter_config.json").exists()), None)
    if adapter is None:
        raise SystemExit(f"no adapter under {out}: {sorted(p.name for p in root.iterdir())}")
    merged = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16), str(adapter)).merge_and_unload()
    merged.save_pretrained(root / "merged", safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(root / "merged")
    return str(root / "merged")


@app.function(image=image, gpu="H100:2", volumes={VOL_PATH: volume}, secrets=[keys], timeout=8 * 3600)
def train(run: str, max_steps: int = 10, ablation: str = "", seed: int = 13, base: str = BASE_SFT,
          audit_every_s: int = 600) -> dict:
    import yaml

    out = f"{VOL_PATH}/checkpoints/{run}"
    tdir = f"{out}/trainer"          # Halo refuses a non-empty output_dir; logs/configs live one level up
    if Path(tdir).exists() and any(Path(tdir).iterdir()):
        raise SystemExit(f"{tdir} exists and is not empty: pick a new --run")
    Path(out).mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo/tmp").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    server = _start_server(base, out)
    url = "http://127.0.0.1:8000"
    _wait_health(url, server, out)
    print(f"server healthy after {time.time() - t0:.0f}s", flush=True)

    cfg = yaml.safe_load(Path(f"{PROJ}/configs/grpo_env_qwen3_4b_idiom.yaml").read_text())
    cfg.update({"model_name_or_path": base, "dataset": [f"{PROJ}/data/grpo_train.jsonl"], "output_dir": tdir,
                "rollout_server_url": url, "max_steps": max_steps, "seed": seed, "report_to": "none",
                "rollout_connection_timeout": 600})
    if max_steps <= 20:
        cfg.update({"eval_strategy": "no", "save_steps": max_steps, "warmup_steps": 2})
    if ablation == "reference_only":      # drop the judge term: rule reward (gates x chrF x literal penalty) only
        cfg["rewards"] = [r for r in cfg["rewards"] if r.get("source") != "judge"]
    elif ablation == "judge_only":
        for r in cfg["rewards"]:
            if r.get("source") == "environment":
                r["weight"] = 0.0
    elif ablation:
        raise SystemExit(f"unknown ablation {ablation}")
    Path("/tmp/grpo_run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    Path(out, "run_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    env = {**os.environ, "VLLM_GROUP_HOST": "127.0.0.1", "CUDA_VISIBLE_DEVICES": "0",
           "DIST_NCCL_TIMEOUT_MINUTES": "60"}
    stop = threading.Event()
    threading.Thread(target=_audit_loop, args=(out, tdir, audit_every_s, stop), daemon=True).start()
    log = open(f"{out}/train.log", "w")
    proc = subprocess.Popen(["torchrun", "--nproc_per_node=1", "--master_port=29511", f"{PROJ}/idiom_rl/train_env_grpo.py",
                             "/tmp/grpo_run.yaml"], cwd="/workspace", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
    rc = proc.wait()
    log.close()
    stop.set()
    server.terminate()
    info = {"run": run, "rc": rc, "seconds": round(time.time() - t0)}
    subprocess.run(["python", f"{PROJ}/scripts/audit_completions.py", f"{tdir}/completions", "--out", f"{out}/audit.json",
                    "--data", f"{PROJ}/data/grpo_train.jsonl"])
    if rc == 0:
        info["merged"] = _merge(tdir, base)
    volume.commit()
    print(json.dumps(info), flush=True)
    return info


@app.local_entrypoint()
def grpo(run: str = "grpo_smoke", max_steps: int = 10, ablation: str = "", seed: int = 13, base: str = BASE_SFT) -> None:
    print(train.remote(run=run, max_steps=max_steps, ablation=ablation, seed=seed, base=base))
