#!/usr/bin/env bash
# Start the actor vLLM server(s) used by ver1 and ver2 (Qwen3-32B-AWQ, thinking off, prefix caching, prompt-logprob
# requests allowed to read the prefix cache through scripts/vllm_serve_prompt_cache.py).
#
#   scripts/serve_vllm.sh split   # one server per GPU on :8000 and :8002 (>= 32 GB per GPU, e.g. 2 x RTX 5090)
#   scripts/serve_vllm.sh tp      # one tensor-parallel server on :8000 over 2 GPUs (e.g. 2 x RTX 4090); use PORTS=8000
#   scripts/serve_vllm.sh pairs   # two tensor-parallel servers over GPUs 0,1 (:8000) and 2,3 (:8002) (e.g. 4 x RTX 3090)
#
# ver1 on four servers (scripts/run_v1_4s.sh): WebArena keeps Qwen3-32B-AWQ, ALFWorld uses Qwen3-8B (bf16, served as
# qwen3-8b, one server per 24 GB GPU) on its own ports, so an ALFWorld job can never reach the 32B server by accident.
#   scripts/serve_vllm.sh wa2     # = split: 32B on GPU 0 (:8000) and GPU 1 (:8002)               (s5090: 2 x RTX 5090)
#   scripts/serve_vllm.sh wa_pairs  # = pairs: 32B tp2 on GPUs 0,1 (:8000) and GPUs 2,3 (:8002)    (a3090, b3090: 4 x RTX 3090)
#   scripts/serve_vllm.sh wa_alf  # 32B tp2 on GPUs 0,1 (:8000); 8B on GPU 2 (:8004) and GPU 3 (:8006) (4 x RTX 3090; not used
#                                 # by the current layout)
#   scripts/serve_vllm.sh alf2    # 8B on GPU 0 (:8004) and GPU 1 (:8006)                          (r4090: 2 x RTX 4090)
#   scripts/serve_vllm.sh alf4    # 8B on GPUs 0-3 (:8004, :8006, :8012, :8014)                    (4 x RTX 3090, ALFWorld only)
#   scripts/serve_vllm.sh wa_tp   # = tp: 32B tp2 on GPUs 0,1 (:8000)          (r4090 after ALFWorld, with the 8B stopped)
#   ALF_TP=2 with wa_alf / alf2: one 8B tp2 server on :8004 instead (if one GPU leaves < 32,768 KV tokens)
#
# --dtype bfloat16 (DTYPE): in float16 (vLLM's default for AWQ) Qwen3's activations overflow on long contexts (WebArena
# pages of ~4k+ tokens): the logprobs become inf/NaN and vLLM answers HTTP 400 "Out of range float values" (seen on
# RTX 3090 and RTX 5090, 2026-12-03). bfloat16 has the range of float32.
#
# --max-num-batched-tokens (BATCHED, 2048) and --gpu-memory-utilization (24 GB GPUs: 0.88): prompt-logprob requests
# (policy scores) materialize float32 logits of every prompt token in a scheduler step (152k vocabulary: ~0.6 MB per
# token), and with tensor parallelism all-gather them. With vLLM's default step size and 0.92 a 32B tp2 server on
# 2 x RTX 3090 died of CUDA OOM in that all-gather (2026-12-08, a JitRL scoring request); 2048 tokens bound it to ~1.2 GB.
#
# --max-logprobs bounds the top-k of the ver2 world-model class set (spec_ver2 3.11 / 7). 20 is the default;
# raise it (e.g. 100) to widen the class set, and pass the same value as --topk to ver2.
set -euo pipefail
MODE=${1:-split}
TOPK=${TOPK:-20}
DTYPE=${DTYPE:-bfloat16}
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
BATCHED=${BATCHED:-2048}
UTIL24=${UTIL24:-0.88}   # 24 GB GPUs (RTX 3090 / 4090)
UTIL32=${UTIL32:-0.92}   # 32 GB GPUs (RTX 5090)
ACTOR=(--model Qwen/Qwen3-32B-AWQ --served-model-name qwen3-32b --max-logprobs "$TOPK" --dtype "$DTYPE" --enable-prefix-caching
       --enable-prompt-tokens-details --max-model-len 32768 --max-num-batched-tokens "$BATCHED")
ALF_REVISION=${ALF_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}   # Qwen/Qwen3-8B main on 2026-12-07
ALF=(--model Qwen/Qwen3-8B --revision "$ALF_REVISION" --served-model-name qwen3-8b --max-logprobs "$TOPK" --dtype "$DTYPE"
     --enable-prefix-caching --enable-prompt-tokens-details --max-model-len 32768 --max-num-batched-tokens "$BATCHED")
ALF_TP=${ALF_TP:-1}
export VLLM_USE_FLASHINFER_SAMPLER=0
alf_servers() {  # alf_servers <first GPU>: 8B on GPU g (:8004) and g+1 (:8006), or one tp2 server on :8004
  local g0=$1 g
  if [[ $ALF_TP == 2 ]]; then
    CUDA_VISIBLE_DEVICES=$g0,$((g0 + 1)) nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ALF[@]}" \
      --tensor-parallel-size 2 --gpu-memory-utilization "$UTIL24" --max-num-seqs 32 --port 8004 > vllm_alf_tp.log 2>&1 &
    return
  fi
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$((g0 + g)) nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ALF[@]}" \
      --gpu-memory-utilization "$UTIL24" --max-num-seqs 16 --port $((8004 + 2 * g)) > vllm_alf$g.log 2>&1 &
  done
}
case "$MODE" in
  split)
    for g in 0 1; do
      CUDA_VISIBLE_DEVICES=$g nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
        --gpu-memory-utilization "$UTIL32" --max-num-seqs 16 --port $((8000 + 2 * g)) > vllm_$g.log 2>&1 &
    done ;;
  tp)
    CUDA_VISIBLE_DEVICES=0,1 nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
      --tensor-parallel-size 2 --gpu-memory-utilization "$UTIL24" --max-num-seqs 32 --port 8000 > vllm_tp.log 2>&1 & ;;
  pairs)
    for g in 0 1; do
      CUDA_VISIBLE_DEVICES=$((2 * g)),$((2 * g + 1)) nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
        --tensor-parallel-size 2 --gpu-memory-utilization "$UTIL24" --max-num-seqs 16 --port $((8000 + 2 * g)) > vllm_pair$g.log 2>&1 &
    done ;;
  wa2)
    for g in 0 1; do
      CUDA_VISIBLE_DEVICES=$g nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
        --gpu-memory-utilization "$UTIL32" --max-num-seqs 16 --port $((8000 + 2 * g)) > vllm_wa$g.log 2>&1 &
    done ;;
  wa_pairs)
    for g in 0 1; do
      CUDA_VISIBLE_DEVICES=$((2 * g)),$((2 * g + 1)) nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
        --tensor-parallel-size 2 --gpu-memory-utilization "$UTIL24" --max-num-seqs 16 --port $((8000 + 2 * g)) > vllm_wa$g.log 2>&1 &
    done ;;
  wa_tp)
    CUDA_VISIBLE_DEVICES=0,1 nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
      --tensor-parallel-size 2 --gpu-memory-utilization "$UTIL24" --max-num-seqs 32 --port 8000 > vllm_wa0.log 2>&1 & ;;
  wa_alf)
    CUDA_VISIBLE_DEVICES=0,1 nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ACTOR[@]}" \
      --tensor-parallel-size 2 --gpu-memory-utilization "$UTIL24" --max-num-seqs 16 --port 8000 > vllm_wa0.log 2>&1 &
    alf_servers 2 ;;
  alf2)
    alf_servers 0 ;;
  alf4)  # 8B on each of GPUs 0-3 (:8004, :8006, :8012, :8014; :8010 is the embedding server)
    for g in 0 1 2 3; do
      port=$((g < 2 ? 8004 + 2 * g : 8008 + 2 * g))
      CUDA_VISIBLE_DEVICES=$g nohup "$PY" "$HERE/vllm_serve_prompt_cache.py" "${ALF[@]}" \
        --gpu-memory-utilization "$UTIL24" --max-num-seqs 16 --port "$port" > vllm_alf$g.log 2>&1 &
    done ;;
  *) echo "usage: $0 split|tp|pairs|wa2|wa_pairs|wa_tp|wa_alf|alf2|alf4" >&2; exit 1 ;;
esac
