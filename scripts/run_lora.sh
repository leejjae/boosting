#!/usr/bin/env bash
# LoRA baseline of rl2 (ver1/lora_rl.py, GRPO objective), s5090 only: one adapter per room from the same rollouts
# (data/alf_rollouts_pibar_v2.json), served by vLLM next to the base model, evaluated in the pi_bar form with 1 and with
# 8 sampled thoughts (ver1/rl2.py eval --arm lora_grpo1 | lora_grpo8).
#
#   scripts/run_lora.sh <phase ...>
#   serve0   8B on GPU 0 (:8004), as scripts/serve_vllm.sh alf2 does for that GPU
#   train    the four adapters on GPU $GPU (default 1), kitchen first; that GPU must be free (no vLLM on it)
#   serve1   8B with the four adapters on GPU 1 (:8006): model names qwen3-8b and lora_grpo_<room>
#   smoke    one task of lora_grpo1 (bathroom) on :8006
#   eval     arms lora_grpo1 and lora_grpo8, 134 tasks each, on :8006
#   status
# Environment: PYL=/workspace/venvs/lora/bin/python  PY=/workspace/venvs/jitrl/bin/python  RUNS=runs/rl2  GPU=1
set -euo pipefail
PHASES=("${@:?usage: scripts/run_lora.sh serve0|train|serve1|smoke|eval|status ...}")
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYL=${PYL:-/workspace/venvs/lora/bin/python}
VLLM_PYTHON=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
RUNS=${RUNS:-runs/rl2}
GPU=${GPU:-1}
SHARDS=${SHARDS:-2}
ROOMS=(kitchen living_room bedroom bathroom)
ALF_REVISION=${ALF_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}
ALF=(--model Qwen/Qwen3-8B --revision "$ALF_REVISION" --served-model-name qwen3-8b --max-logprobs "${TOPK:-20}" --dtype bfloat16
     --enable-prefix-caching --enable-prompt-tokens-details --max-model-len 32768 --max-num-batched-tokens "${BATCHED:-2048}"
     --gpu-memory-utilization "${UTIL24:-0.88}" --max-num-seqs 16)
export VLLM_USE_FLASHINFER_SAMPLER=0
LOGS=logs/rl2/lora
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T %Z')] $*" | tee -a "$LOGS/progress.txt"; }
up() { curl -sf -m 5 "localhost:$1/v1/models" > /dev/null; }
wait_up() { local t; for t in $(seq 1 120); do up "$1" && return 0; sleep 10; done; return 1; }
gpu_free() { [[ $(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 2000 ]]; }

for ph in "${PHASES[@]}"; do
  case $ph in
    serve0)
      if up 8004; then say "vLLM :8004 already up"; else
        CUDA_VISIBLE_DEVICES=0 nohup "$VLLM_PYTHON" scripts/vllm_serve_prompt_cache.py "${ALF[@]}" --port 8004 > vllm_alf0.log 2>&1 &
        wait_up 8004 && say "vLLM :8004 up" || { say "vLLM :8004 did not come up (vllm_alf0.log)"; exit 1; }
      fi ;;
    train)
      gpu_free "$GPU" || { say "GPU $GPU is in use: not training"; exit 1; }
      for r in "${ROOMS[@]}"; do
        say "start lora_grpo $r (GPU $GPU)"
        if CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONUNBUFFERED=1 "$PYL" ver1/lora_rl.py train --room "$r" --out "$RUNS" > "$LOGS/train_$r.log" 2>&1
        then say "done  lora_grpo $r: $(tail -n 1 "$LOGS/train_$r.log")"; else say "FAILED lora_grpo $r (see $LOGS/train_$r.log)"; exit 1; fi
      done ;;
    serve1)
      if up 8006; then say "vLLM :8006 already up"; else
        mods=()
        for r in "${ROOMS[@]}"; do
          [[ -d $RUNS/lora/grpo/$r/adapter ]] || { say "no adapter of $r"; exit 1; }
          mods+=("lora_grpo_$r=$ROOT/$RUNS/lora/grpo/$r/adapter")
        done
        CUDA_VISIBLE_DEVICES=1 nohup "$VLLM_PYTHON" scripts/vllm_serve_prompt_cache.py "${ALF[@]}" --port 8006 \
          --enable-lora --max-lora-rank 16 --max-loras 4 --lora-modules "${mods[@]}" > vllm_alf1.log 2>&1 &
        wait_up 8006 && say "vLLM :8006 up ($(curl -s localhost:8006/v1/models | "$PY" -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])'))" \
          || { say "vLLM :8006 did not come up (vllm_alf1.log)"; exit 1; }
      fi ;;
    smoke)
      say "start lora smoke"
      if BOOST_MODEL=qwen3-8b PYTHONUNBUFFERED=1 "$PY" ver1/rl2.py eval --room bathroom --arm lora_grpo1 --limit 1 --port 8006 \
           --out runs/rl2_smoke > "$LOGS/smoke.log" 2>&1; then say "lora smoke passed: $(tail -n 1 "$LOGS/smoke.log")"; else say "lora smoke FAILED (see $LOGS/smoke.log)"; exit 1; fi ;;
    eval)
      say "START lora eval"
      fail=0
      for a in lora_grpo1 lora_grpo8; do
        pids=()
        for r in "${ROOMS[@]}"; do
          n=$SHARDS; [[ $r == kitchen ]] && n=$((2 * SHARDS))
          for s in $(seq 0 $((n - 1))); do
            ( BOOST_MODEL=qwen3-8b PYTHONUNBUFFERED=1 "$PY" ver1/rl2.py eval --room "$r" --arm "$a" --shard "$s/$n" --port 8006 \
                --out "$RUNS" > "$LOGS/eval_${a}_${r}_$s.log" 2>&1 || { say "FAILED eval_${a}_${r}_$s"; exit 1; } ) &
            pids+=($!)
          done
        done
        for p in "${pids[@]}"; do wait "$p" || fail=1; done
        say "done  $a"
      done
      [[ $fail == 0 ]] && say "COMPLETE lora eval" || say "NOT COMPLETE lora eval" ;;
    status)
      for r in "${ROOMS[@]}"; do
        f=$RUNS/lora/grpo/$r/train.json
        [[ -f $f ]] && "$PY" -c "import json,sys; d=json.load(open('$f')); print('$r', 'steps', d['steps'], 'train', d['train_seconds'], 's, old logp', d['old_logp_seconds'], 's, passes', d['forward_backward_passes'], [round(x['objective'],4) for x in d['log']])" || echo "$r: not trained"
      done
      "$PY" ver1/rl2.py report --out "$RUNS" | grep "eval lora" || true ;;
    *) echo "unknown phase $ph" >&2; exit 1 ;;
  esac
done
