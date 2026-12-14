#!/usr/bin/env bash
# LoRA of rl3 on s5090 (GUIDE_rl3.md): GRPO on the ReAct output (thought + action tokens), 3 batches like every other
# method. One lane per GPU, rooms one after another in a lane (GPU 0: kitchen, living_room; GPU 1: bedroom, bathroom):
#
#   round r = 1, 2, 3:  train  ver1/lora_rl.py on batch r, from the adapter of round r - 1, eps 0.2. Round 1 is rl2's
#                              lora_grpo adapter (the same batch, data/alf_rollouts_pibar_v2.json, and the same settings):
#                              runs/rl2/lora/grpo/<room> is linked, not trained again
#                       merge  the adapter folded into the bf16 base (vLLM's LoRA path crashes with prompt-logprob requests)
#                       serve  the merged model on the lane's GPU, served as lora_r<r>_<room>
#                       roll   batch r + 1 under it, one sampled thought per step (ver1/rl3.py roll --policy lora
#                              --thoughts 1: the thought and the action the LoRA policy writes; batch 4 is only counted)
#   after round 3:      eval   arms lora_grpo1 and lora_grpo8 (1 / 8 thoughts, as rl2), 134 tasks over the 4 rooms
#
#   scripts/run_lora3.sh all | status | export
# The GPUs must be free: the base 8B servers of this server are stopped (by PID) before this script runs.
# Environment: PYL=/workspace/venvs/lora/bin/python  PY=/workspace/venvs/jitrl/bin/python  RUNS=runs/rl3  PROCS=4  SHARDS=2
set -euo pipefail
PHASES=("${@:-all}")
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYL=${PYL:-/workspace/venvs/lora/bin/python}
VLLM_PYTHON=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
RUNS=${RUNS:-runs/rl3}
PROCS=${PROCS:-4}
SHARDS=${SHARDS:-2}
ROUNDS=3
ROLL1=data/alf_rollouts_pibar_v2.json
SRV=(--max-logprobs "${TOPK:-20}" --dtype bfloat16
     --enable-prefix-caching --enable-prompt-tokens-details --max-model-len 32768 --max-num-batched-tokens "${BATCHED:-2048}"
     --gpu-memory-utilization "${UTIL24:-0.88}" --max-num-seqs 16)   # the settings of scripts/serve_vllm.sh alf2
export VLLM_USE_FLASHINFER_SAMPLER=0
LOGS=logs/rl3/lora
mkdir -p "$LOGS" "$RUNS/lora/batches"
say() { echo "[$(date '+%F %T %Z')] $*" | tee -a "$LOGS/progress.txt"; }
up() { curl -sf -m 5 "localhost:$1/v1/models" > /dev/null; }
wait_up() { local t; for t in $(seq 1 120); do up "$1" && return 0; sleep 10; done; return 1; }
gpu_free() { [[ $(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 2000 ]]; }
wait_free() { local t; for t in $(seq 1 60); do gpu_free "$1" && return 0; sleep 5; done; return 1; }
batch_done() { [[ $(ls "$RUNS/roll/lora/$1/r$2"/*_a*.json 2>/dev/null | wc -l) -ge 24 ]]; }

lane_room() {  # lane_room <gpu> <port> <room>
  local g=$1 port=$2 r=$3 k tag prev batch m spid s pids n
  for k in $(seq 1 $ROUNDS); do
    tag=think_r$k
    if [[ $k == 1 ]]; then batch=$ROLL1; prev=()
      if [[ ! -e $RUNS/lora/$tag/$r && -f $ROOT/runs/rl2/lora/grpo/$r/train.json ]]; then   # rl2's adapter = round 1
        mkdir -p "$RUNS/lora/$tag" && ln -s "$ROOT/runs/rl2/lora/grpo/$r" "$RUNS/lora/$tag/$r" && say "round 1 of $r: rl2's adapter"
      fi
    else
      batch=$RUNS/lora/batches/${r}_r$k.json
      "$PY" ver1/rl3.py batch --out "$RUNS" --room "$r" --round "$k" --policy lora --dest "$batch" >> "$LOGS/batch_$r.log" 2>&1
      prev=(--init_adapter "$RUNS/lora/think_r$((k - 1))/$r/adapter")
    fi
    wait_free "$g" || { say "GPU $g is in use: not training $r round $k"; return 1; }
    say "train $r round $k (GPU $g)"
    CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONUNBUFFERED=1 "$PYL" ver1/lora_rl.py train --room "$r" \
      --form think --out "$RUNS" --rollouts "$batch" --tag "$tag" --eps 0.2 "${prev[@]}" >> "$LOGS/train_${r}_r$k.log" 2>&1 \
      || { say "FAILED train $r round $k"; return 1; }
    CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONUNBUFFERED=1 "$PYL" ver1/lora_rl.py merge --room "$r" \
      --tag "$tag" --out "$RUNS" >> "$LOGS/merge_${r}_r$k.log" 2>&1 || { say "FAILED merge $r round $k"; return 1; }
    m=$ROOT/$RUNS/lora/$tag/$r/merged
    if batch_done "$r" $((k + 1)) && { [[ $k -lt $ROUNDS ]] || [[ -e $RUNS/lora/eval_done_$r ]]; }; then
      say "batch $((k + 1)) of $r is there"; [[ $k == 1 ]] || rm -rf "$m"; continue
    fi
    up "$port" && { say "port $port is in use: not serving lora_r${k}_$r"; return 1; }
    CUDA_VISIBLE_DEVICES=$g nohup "$VLLM_PYTHON" scripts/vllm_serve_prompt_cache.py --model "$m" --served-model-name "lora_r${k}_$r" \
      "${SRV[@]}" --port "$port" > "$LOGS/vllm_${r}_r$k.log" 2>&1 &
    spid=$!
    wait_up "$port" || { say "vLLM lora_r${k}_$r did not come up ($LOGS/vllm_${r}_r$k.log)"; kill -TERM "$spid" 2>/dev/null; return 1; }
    say "serving lora_r${k}_$r on :$port (pid $spid); batch $((k + 1))"
    pids=()
    for s in $(seq 0 $((PROCS - 1))); do
      BOOST_MODEL=qwen3-8b PYTHONUNBUFFERED=1 "$PY" ver1/rl3.py roll --out "$RUNS" --room "$r" --round $((k + 1)) --policy lora \
        --model "lora_r${k}_$r" --thoughts 1 --shard "$s/$PROCS" --port "$port" >> "$LOGS/roll_${r}_r$((k + 1))_$s.log" 2>&1 &
      pids+=($!)
    done
    if [[ $k == "$ROUNDS" ]]; then   # the final adapter: the test tasks too
      n=$SHARDS; [[ $r == kitchen ]] && n=$((2 * SHARDS))
      for a in lora_grpo1 lora_grpo8; do
        for s in $(seq 0 $((n - 1))); do
          BOOST_MODEL=qwen3-8b PYTHONUNBUFFERED=1 "$PY" ver1/rl3.py eval --out "$RUNS" --room "$r" --arm "$a" \
            --model "lora_r${k}_$r" --shard "$s/$n" --port "$port" >> "$LOGS/eval_${a}_${r}_$s.log" 2>&1 &
          pids+=($!)
        done
      done
    fi
    local fail=0
    for s in "${pids[@]}"; do wait "$s" || fail=1; done
    kill -TERM "$spid" 2>/dev/null || true   # the server this lane started, by PID
    wait "$spid" 2>/dev/null || true
    wait_free "$g" || true
    [[ $fail == 0 ]] || { say "FAILED batch $((k + 1)) / eval of $r"; return 1; }
    [[ $k == "$ROUNDS" ]] && touch "$RUNS/lora/eval_done_$r"
    [[ $k == 1 ]] || rm -rf "$m"   # 16 GB; the adapter stays (round 1 is rl2's: kept)
    say "done  $r round $k: batch $((k + 1)) $("$PY" -c "import sys, json, glob; fs = glob.glob('$RUNS/roll/lora/$r/r$((k + 1))/*_a*.json'); print(sum(json.load(open(f))['success'] for f in fs), 'of', len(fs))")"
  done
}

lane() {  # lane <gpu> <port> <room ...>
  local g=$1 port=$2 r fail=0; shift 2
  for r in "$@"; do lane_room "$g" "$port" "$r" || fail=1; done
  return $fail
}

for ph in "${PHASES[@]}"; do
  case $ph in
    all)
      [[ -f $ROLL1 ]] || { say "missing $ROLL1"; exit 1; }
      say "START lora rl3 (git $(git rev-parse --short HEAD))"
      lane 0 8004 kitchen living_room & p0=$!
      lane 1 8006 bedroom bathroom & p1=$!
      f=0; wait $p0 || f=1; wait $p1 || f=1
      [[ $f == 0 ]] && say "COMPLETE lora rl3" || say "NOT COMPLETE lora rl3" ;;
    status)
      for r in kitchen living_room bedroom bathroom; do
        line="$r:"
        for k in 2 3 4; do line+=" r$k $(ls "$RUNS/roll/lora/$r/r$k"/*_a*.json 2>/dev/null | wc -l)/24"; done
        echo "$line, test $(ls "$RUNS/eval/lora_grpo1/$r"/task_*.json 2>/dev/null | wc -l) $(ls "$RUNS/eval/lora_grpo8/$r"/task_*.json 2>/dev/null | wc -l)"
      done ;;
    export)
      "$PY" - "$RUNS" "$(git rev-parse --short HEAD)" <<'PYEOF'
import glob, json, os, sys
runs, rev = sys.argv[1], sys.argv[2]
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
out = dict(server='s5090', git=rev, method='lora_grpo', setting='ALFWorld rl3 LoRA: GRPO on the thought + action tokens, '
           '3 batches (batch 1 shared, round 1 = rl2 adapter), eps 0.2, rank 16, 4 epochs per batch, merged and served by vLLM',
           train={}, batches={}, methods={})
for r in rooms:
    out['train'][r] = [json.load(open(f)) for f in sorted(glob.glob(f'{runs}/lora/think_r*/{r}/train.json'))]
    out['batches'][r] = {}
    for k in (2, 3, 4):
        fs = glob.glob(f'{runs}/roll/lora/{r}/r{k}/*_a*.json')
        out['batches'][r][k] = dict(n=len(fs), successes=sum(json.load(open(f))['success'] for f in fs),
                                    seconds=sum(json.load(open(f))['elapsed_seconds'] for f in fs))
for a in ('lora_grpo1', 'lora_grpo8'):
    out['methods'][a] = {}
    for r in rooms:
        rows = []
        for f in sorted(glob.glob(f'{runs}/eval/{a}/{r}/task_*.json')):
            d = json.load(open(f))
            rows.append(dict(index=d['index'], task_type=d['task_type'], success=d['success'], steps=len(d['steps']), seconds=d.get('elapsed_seconds')))
        out['methods'][a][r] = dict(tasks=rows)
os.makedirs('docs/results', exist_ok=True)
json.dump(out, open('docs/results/rl3_lora_s5090.json', 'w'))
print('wrote docs/results/rl3_lora_s5090.json')
PYEOF
      ;;
    *) echo "unknown phase $ph" >&2; exit 1 ;;
  esac
done
