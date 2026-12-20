#!/usr/bin/env bash
# Production launcher for Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview)
# on 4x 80 GiB NVIDIA A100 / GA100 PCIe (sm_80).
#
# Usage:
#   # From a local checkpoint directory (strongly recommended on NVMe):
#   MODEL_SRC=/path/to/NemoChonk-Flash-422B-A24B-Preview ./scripts/serve-flash-a100.sh serve
#
#   # Or directly from HuggingFace Hub (set HF_TOKEN if gated):
#   MODEL_ID=mistralai/NemoChonk-Flash-422B-A24B-Preview ./scripts/serve-flash-a100.sh serve
#
#   ./scripts/serve-flash-a100.sh [serve|stop|logs|status]
set -euo pipefail

IMAGE="${IMAGE:-mistral5-flash-a100:sm80}"
NAME="${NAME:-mistral5-flash-a100}"
MODEL_SRC="${MODEL_SRC:-}"
MODEL_ID="${MODEL_ID:-mistralai/NemoChonk-Flash-422B-A24B-Preview}"
GPUS="${GPUS:-0,1,2,3}"
PORT="${PORT:-8087}"

# Verified 4x A100 80GB defaults (~840K-token FP8 KV cache pool, 1.28x 640K ctx)
MAX_LEN="${MAX_LEN:-655360}"
MAX_SEQS="${MAX_SEQS:-16}"
MAX_BATCH_TOKENS="${MAX_BATCH_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.98}"
KV_DTYPE="${KV_DTYPE:-fp8_ds_mla}"

# SM80 routed MoE backend (marlin beats humming 1.45-2.3x on A100) + EP=4 + overlap
MOE_BACKEND="${MOE_BACKEND:-marlin}"
EP="${EP:-1}"
MOE_OVERLAP="${MOE_OVERLAP:-1}"

# 3-token MTP speculative decoding (lossless verification)
MTP="${MTP:-1}"
SPEC_K="${SPEC_K:-3}"
DRAFT_HEAD="${DRAFT_HEAD:-int4}"

# Set CUSTOM_AR=1 only if you have NVLink / tested P2P custom all-reduce
CUSTOM_AR="${CUSTOM_AR:-0}"

# Sparse piecewise prefill CUDA graphs up to 1,408 tokens
PREFILL_CG="${PREFILL_CG:-[1,2,4,8,16,32,64,128,256,384,512,768,1024,1408]}"

CACHE="${CACHE:-$HOME/.cache/vllm-mistral5-flash-a100}"
READY_TIMEOUT="${READY_TIMEOUT:-3600}"

case "${1:-serve}" in
  stop)   docker rm -f "$NAME"; exit ;;
  logs)   exec docker logs -f --tail 200 "$NAME" ;;
  status) docker ps -a --filter "name=^${NAME}$"; curl -s "http://127.0.0.1:${PORT}/v1/models" || true; echo; exit ;;
  serve)  ;;
  *)      echo "usage: $0 [serve|stop|logs|status]" >&2; exit 2 ;;
esac

model_mounts=()
model_arg="$MODEL_ID"
if [ -n "$MODEL_SRC" ]; then
  test -f "$MODEL_SRC/params.json" && test -f "$MODEL_SRC/tekken.json"
  model_mounts+=(-v "$MODEL_SRC:/model:ro")
  model_arg=/model
fi

extra_args=()
if [ "$CUSTOM_AR" != "1" ]; then
  extra_args+=(--disable-custom-all-reduce)
fi
if [ "$EP" = "1" ]; then
  extra_args+=(--enable-expert-parallel)
fi
if [ "$MTP" = "1" ]; then
  extra_args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC_K}")
fi
if [ -n "$PREFILL_CG" ]; then
  extra_args+=(--compilation-config "{\"prefill_cudagraph_capture_token_sizes\":$PREFILL_CG}")
fi

hf_env=()
if [ -n "${HF_TOKEN:-}" ]; then
  hf_env+=(-e HF_TOKEN="$HF_TOKEN")
fi

mkdir -p "$CACHE/tmp"
docker rm -f "$NAME" >/dev/null 2>&1 || true

exec docker run -d --name "$NAME" --restart=no \
  --gpus "\"device=${GPUS}\"" --network host --ipc host \
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  -e NCCL_IB_DISABLE=1 \
  -e PYTHONUNBUFFERED=1 \
  -e TMPDIR=/root/.cache/tmp \
  -e VLLM_ENGINE_READY_TIMEOUT_S="$READY_TIMEOUT" \
  -e VLLM_ML5_SM80_MOE_BACKEND="$MOE_BACKEND" \
  -e VLLM_MISTRAL_ROUTED_MOE_OVERLAP="$MOE_OVERLAP" \
  -e VLLM_MTP_DRAFT_HEAD="$DRAFT_HEAD" \
  "${hf_env[@]}" \
  "${model_mounts[@]}" \
  -v "$CACHE":/root/.cache \
  ${DOCKER_EXTRA:-} \
  --entrypoint python3 \
  "$IMAGE" -m vllm.entrypoints.openai.api_server \
  --model "$model_arg" --host 0.0.0.0 --port "$PORT" --sse-keep-alive-interval 15 \
  --served-model-name mistral-5-flash mistralai/NemoChonk-Flash-422B-A24B-Preview \
  --tokenizer-mode mistral --config-format mistral --load-format mistral --trust-remote-code \
  --dtype bfloat16 --tensor-parallel-size 4 \
  --kv-cache-dtype "$KV_DTYPE" \
  --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$MAX_BATCH_TOKENS" \
  --enable-prefix-caching --enable-auto-tool-choice \
  --reasoning-parser mistral --tool-call-parser mistral \
  "${extra_args[@]}" \
  ${EXTRA_ARGS:-}
