#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENROUTER_API_KEY:?Required for GRPO}"
: "${HF_TOKEN:?Required by the training setup}"
sha256sum -c splits.sha256
prefix="${1:-replay_$(date +%s)}"
[[ "$prefix" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
modal run modal/halo_modal.py::sft --run "${prefix}_sft" --epochs 2
modal run modal/grpo_modal.py::grpo --run "${prefix}_grpo" --base "/mnt/halo/checkpoints/${prefix}_sft/merged" --max-steps 200 --seed 13
