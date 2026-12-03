#!/usr/bin/env bash
# Start the actor vLLM server(s) used by ver1 and ver2 (Qwen3-32B-AWQ, thinking off, prefix caching, prompt-logprob
# requests allowed to read the prefix cache through scripts/vllm_serve_prompt_cache.py).
#
#   scripts/serve_vllm.sh split   # one server per GPU on :8000 and :8002 (>= 32 GB per GPU, e.g. 2 x RTX 5090)
#   scripts/serve_vllm.sh tp      # one tensor-parallel server on :8000 over 2 GPUs (e.g. 2 x RTX 4090); use PORTS=8000
#   scripts/serve_vllm.sh pairs   # two tensor-parallel servers over GPUs 0,1 (:8000) and 2,3 (:8002) (e.g. 4 x RTX 3090)
#
# --max-logprobs bounds the top-k of the ver2 world-model class set (spec_ver2 3.11 / 7). 20 is the default;
# raise it (e.g. 100) to widen the class set, and pass the same value as --topk to ver2.
set -euo pipefail
MODE=${1:-split}
TOPK=${TOPK:-20}
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
ACTOR=(--model Qwen/Qwen3-32B-AWQ --served-model-name qwen3-32b --max-logprobs "$TOPK" --enable-prefix-caching
       --enable-prompt-tokens-details --max-model-len 32768)
export VLLM_USE_FLASHINFER_SAMPLER=0
case "$MODE" in
  split)
    for g in 0 1; do
      CUDA_VISIBLE_DEVICES=$g nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
        --gpu-memory-utilization 0.94 --max-num-seqs 16 --port $((8000 + 2 * g)) > vllm_$g.log 2>&1 &
    done ;;
  tp)
    CUDA_VISIBLE_DEVICES=0,1 nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
      --tensor-parallel-size 2 --gpu-memory-utilization 0.94 --max-num-seqs 32 --port 8000 > vllm_tp.log 2>&1 & ;;
  pairs)
    for g in 0 1; do
      CUDA_VISIBLE_DEVICES=$((2 * g)),$((2 * g + 1)) nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
        --tensor-parallel-size 2 --gpu-memory-utilization 0.92 --max-num-seqs 16 --port $((8000 + 2 * g)) > vllm_pair$g.log 2>&1 &
    done ;;
  *) echo "usage: $0 split|tp|pairs" >&2; exit 1 ;;
esac
