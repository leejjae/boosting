#!/usr/bin/env bash
# LoRA baseline of rl2 (ver1/lora_rl.py, GRPO objective), s5090 only: one adapter per room from the same rollouts
# (data/alf_rollouts_pibar_v2.json), served by vLLM next to the base model, evaluated in the pi_bar form with 1 and with
# 8 sampled thoughts (ver1/rl2.py eval --arm lora_grpo1 | lora_grpo8).
#
#   scripts/run_lora.sh <phase ...>
#   serve0   8B on GPU 0 (:8004), as scripts/serve_vllm.sh alf2 does for that GPU
#   train    the four adapters on GPU $GPU (default 1), kitchen first; that GPU must be free (no vLLM on it)
#   merge    each adapter folded into the base weights (runs/rl2/lora/grpo/<room>/merged, bf16, 16 GB each)
#   eval     arms lora_grpo1 and lora_grpo8, 134 tasks each: room after room, the room's merged model on GPU 1 (:8006)
#            under the model name lora_grpo_<room>; the phase starts and stops that server itself
#   serve1   the base 8B on GPU 1 (:8006), for run_rl2.sh s5090 all afterwards
#   export   docs/results/rl2_lora_s5090.json
# The adapters are not served through vLLM's LoRA runtime: in vLLM 0.25.1 LoRA plus prompt-logprob requests crash the
# engine with a CUDA illegal memory access and can give wrong scores (seen 2026-12-13; upstream issue 68107). The merged
# model agrees with the unmerged adapter: KL 0.0015 against KL 6.2 between adapter and base (kitchen, 40 steps).
#   status
# Environment: PYL=/workspace/venvs/lora/bin/python  PY=/workspace/venvs/jitrl/bin/python  RUNS=runs/rl2  GPU=1
set -euo pipefail
PHASES=("${@:?usage: scripts/run_lora.sh serve0|train|merge|eval|serve1|export|status ...}")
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
SRV=(--max-logprobs "${TOPK:-20}" --dtype bfloat16
     --enable-prefix-caching --enable-prompt-tokens-details --max-model-len 32768 --max-num-batched-tokens "${BATCHED:-2048}"
     --gpu-memory-utilization "${UTIL24:-0.88}" --max-num-seqs 16)   # the settings of scripts/serve_vllm.sh alf2
ALF=(--model Qwen/Qwen3-8B --revision "$ALF_REVISION" --served-model-name qwen3-8b "${SRV[@]}")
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
    merge)   # fold each adapter into the base weights: vLLM 0.25.1 crashes when LoRA and prompt-logprob requests mix
      gpu_free "$GPU" || { say "GPU $GPU is in use: not merging"; exit 1; }
      for r in "${ROOMS[@]}"; do
        CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONUNBUFFERED=1 "$PYL" ver1/lora_rl.py merge --room "$r" --out "$RUNS" > "$LOGS/merge_$r.log" 2>&1 \
          && say "merged $r" || { say "FAILED merge $r (see $LOGS/merge_$r.log)"; exit 1; }
      done ;;
    eval)    # one room at a time: its merged model on GPU $GPU (:8006) under the name lora_grpo_<room>, both arms
      say "START lora eval (merged adapters, GPU $GPU :8006)"
      fail=0
      for r in "${ROOMS[@]}"; do
        m=$ROOT/$RUNS/lora/grpo/$r/merged
        [[ -f $m/merge.json ]] || { say "no merged model of $r (phase merge)"; exit 1; }
        if up 8006; then say "vLLM :8006 is already up: stop it first (PID), it has to serve lora_grpo_$r"; exit 1; fi
        gpu_free "$GPU" || { say "GPU $GPU is in use: not serving lora_grpo_$r"; exit 1; }
        CUDA_VISIBLE_DEVICES=$GPU nohup "$VLLM_PYTHON" scripts/vllm_serve_prompt_cache.py --model "$m" --served-model-name "lora_grpo_$r" \
          "${SRV[@]}" --port 8006 > "vllm_lora_$r.log" 2>&1 &
        spid=$!
        wait_up 8006 || { say "vLLM :8006 (lora_grpo_$r) did not come up (vllm_lora_$r.log)"; exit 1; }
        say "vLLM :8006 up (lora_grpo_$r, pid $spid)"
        n=$SHARDS; [[ $r == kitchen ]] && n=$((2 * SHARDS))
        pids=()
        for a in lora_grpo1 lora_grpo8; do
          for s in $(seq 0 $((n - 1))); do
            ( BOOST_MODEL=qwen3-8b PYTHONUNBUFFERED=1 "$PY" ver1/rl2.py eval --room "$r" --arm "$a" --shard "$s/$n" --port 8006 \
                --out "$RUNS" > "$LOGS/eval_${a}_${r}_$s.log" 2>&1 || { say "FAILED eval_${a}_${r}_$s"; exit 1; } ) &
            pids+=($!)
          done
        done
        rfail=0
        for p in "${pids[@]}"; do wait "$p" || rfail=1; done
        [[ $rfail == 0 ]] && say "done  lora eval $r" || { say "NOT COMPLETE lora eval $r"; fail=1; }
        kill -TERM "$spid" 2>/dev/null || true   # the server this phase started, by PID
        wait "$spid" 2>/dev/null || true
        for t in $(seq 1 60); do gpu_free "$GPU" && break; sleep 5; done
      done
      [[ $fail == 0 ]] && say "COMPLETE lora eval" || say "NOT COMPLETE lora eval" ;;
    serve1)  # the base 8B on GPU 1 (:8006), for scripts/run_rl2.sh s5090 all after the LoRA evaluation
      if up 8006; then say "vLLM :8006 already up ($(curl -s localhost:8006/v1/models | "$PY" -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])'))"; else
        CUDA_VISIBLE_DEVICES=1 nohup "$VLLM_PYTHON" scripts/vllm_serve_prompt_cache.py "${ALF[@]}" --port 8006 > vllm_alf1.log 2>&1 &
        wait_up 8006 && say "vLLM :8006 up" || { say "vLLM :8006 did not come up (vllm_alf1.log)"; exit 1; }
      fi ;;
    export)  # docs/results/rl2_lora_s5090.json: training records and the task results of both arms
      "$PY" - "$RUNS" "$(git rev-parse --short HEAD)" <<'PYEOF'
import glob, json, os, sys
runs, rev = sys.argv[1], sys.argv[2]
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
out = dict(server='s5090', git=rev, method='lora_grpo',
           setting='ALFWorld rl2: one LoRA adapter per room from data/alf_rollouts_pibar_v2.json (GRPO objective, ver1/lora_rl.py), '
                   'merged into the bf16 base weights and served by vLLM as a plain model; evaluated in the pi_bar form',
           train={}, methods={})
for r in rooms:
    t = json.load(open(f'{runs}/lora/grpo/{r}/train.json'))
    m = f'{runs}/lora/grpo/{r}/merged/merge.json'
    out['train'][r] = dict(t, merge=json.load(open(m)) if os.path.exists(m) else None)
for a in ('lora_grpo1', 'lora_grpo8'):
    out['methods'][a] = {}
    for r in rooms:
        rows = []
        for f in sorted(glob.glob(f'{runs}/eval/{a}/{r}/task_*.json')):
            d = json.load(open(f))
            rows.append(dict(index=d['index'], task_type=d['task_type'], success=d['success'], steps=len(d['steps']), seconds=d.get('elapsed_seconds')))
        out['methods'][a][r] = dict(tasks=rows)
os.makedirs('docs/results', exist_ok=True)
json.dump(out, open('docs/results/rl2_lora_s5090.json', 'w'))
print('wrote docs/results/rl2_lora_s5090.json')
PYEOF
      ;;
    status)
      for r in "${ROOMS[@]}"; do
        f=$RUNS/lora/grpo/$r/train.json
        [[ -f $f ]] && "$PY" -c "import json,sys; d=json.load(open('$f')); print('$r', 'steps', d['steps'], 'train', d['train_seconds'], 's, old logp', d['old_logp_seconds'], 's, passes', d['forward_backward_passes'], [round(x['objective'],4) for x in d['log']])" || echo "$r: not trained"
      done
      "$PY" ver1/rl2.py report --out "$RUNS" | grep "eval lora" || true ;;
    *) echo "unknown phase $ph" >&2; exit 1 ;;
  esac
done
