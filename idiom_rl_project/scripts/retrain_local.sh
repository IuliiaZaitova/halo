#!/usr/bin/env bash
# Linux, Docker with NVIDIA runtime, Hopper GPUs. No host credentials passed to containers.
set -euo pipefail
cd "$(dirname "$0")/.."
variant="${1:-rules}"
judge="${2:-google/gemma-4-31B-it}"
seed="${SEED:-13}"
[[ "$variant" =~ ^(local|rules)$ && "$seed" =~ ^1[345]$ ]] || exit 2
sha256sum -c splits.sha256
for port in 8000 8001; do
    if [[ "$port" == 8001 && "$variant" == rules ]]; then continue; fi
    if (echo >/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then echo "Busy port $port"; exit 1; fi
done
mkdir -p checkpoints
out=$(mktemp -d "$PWD/checkpoints/local-$variant-$seed-XXXXXXXX")
echo "Output: $out"
trainer=public.ecr.aws/whitecircle/halo:hopper-1.3.0
server=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
common=(--network host --ipc host -v "$out:/run-idiom" -e HF_HOME=/run-idiom/hf -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 -e NCCL_IB_DISABLE=1)
train=(docker run --rm "${common[@]}" --gpus device=0 -w /workspace --entrypoint ""
    -e PYTHONPATH=/workspace:/project -e HALO_DATA_ROOT=/run-idiom -e CUDA_DEVICE_MAX_CONNECTIONS=1
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HALO_LOCAL_KEY=local-placeholder
    -e VLLM_GROUP_HOST=127.0.0.1 -e DIST_NCCL_TIMEOUT_MINUTES=60)
for dir in configs data scripts idiom_rl; do train+=(-v "$PWD/$dir:/project/$dir:ro"); done
train+=("$trainer")
servers=()
stop_servers() {
    for id in "${servers[@]}"; do docker stop "$id" >/dev/null 2>&1 || true; done
}
trap stop_servers EXIT
start_server() {
    local gpu=$1 port=$2 model=$3 id util=0.85
    if [[ "$port" == 8001 ]]; then util=0.92; fi
    shift 3
    id=$(docker run --rm -d "${common[@]}" --gpus "device=$gpu" --entrypoint vllm "$server" serve "$model" --host 127.0.0.1 --port "$port" --gpu-memory-utilization "$util" "$@")
    servers+=("$id")
    for ((attempt=0;attempt<180;attempt++)); do
        if [[ $(docker inspect -f '{{.State.Running}}' "$id") != true ]]; then echo "Server failed on GPU $gpu"; return 1; fi
        if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then return; fi
        sleep 5
    done
    docker logs --tail 40 "$id"
    return 1
}
configure() {
    "${train[@]}" python /project/scripts/local_train.py "$1" "$2" "$variant" --judge "$judge" --seed "$seed"
}
configure prepare sft
"${train[@]}" python scripts/training/sft.py /run-idiom/sft.yaml
configure merge sft
configure prepare grpo
start_server 1 8000 /run-idiom/sft/merged --max-model-len 2048 --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --moe-backend triton
if [[ "$variant" == local ]]; then
    start_server 2 8001 "$judge" --max-model-len 4096
fi
"${train[@]}" torchrun --nproc_per_node=1 --master_port=29511 /project/idiom_rl/train_env_grpo.py /run-idiom/grpo.yaml 2>&1 | tee "$out/train.log"
configure merge grpo
echo "Merged model: $out/grpo/merged"
