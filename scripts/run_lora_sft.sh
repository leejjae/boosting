#!/usr/bin/env bash
# LoRA SFT baseline of b2lr on ALFWorld, s5090 (2 x RTX 5090): one adapter per room (ver1/lora_sft.py), trained on the
# same 3 demonstrations, prompts and sampled thoughts as boosting (read from runs/b2lr/alf/boost/lr09/cache.sqlite),
# merged into the bf16 base, served by vLLM as a plain model and evaluated with ver1/evaluate.py --arm fewshot --policy
# think (the fewshot arm's policy on the adapted model), on the room's test tasks only.
#
#   scripts/run_lora_sft.sh <phase ...>
#   samples  training samples from the boosting cache (venvs/jitrl; no GPU, no LLM call when every thought is cached)
#   train    the 4 adapters, two queues in parallel: GPU 0 kitchen then bedroom, GPU 1 bathroom then living_room;
#            both GPUs must be free (stop the 8B servers first, by PID)
#   merge    each adapter folded into the base weights (runs/lora_sft/alf/lora/sft/<room>/merged, 16 GB each), same queues
#   eval     GPU 0 (:8004) serves lora_sft_kitchen; GPU 1 (:8006) lora_sft_living_room, then bedroom, then bathroom;
#            the phase starts and stops (by PID) the servers it uses
#   serve    the base 8B on GPU 0 (:8004) and GPU 1 (:8006) again (scripts/serve_vllm.sh alf2)
#   export   docs/results/lora_sft_alf_s5090.json
#   status
# Environment: PY=/workspace/venvs/jitrl/bin/python  PYL=/workspace/venvs/lora/bin/python  RUNS=runs/lora_sft/alf
set -euo pipefail
PHASES=("${@:?usage: scripts/run_lora_sft.sh samples|train|merge|eval|serve|export|status ...}")
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYL=${PYL:-/workspace/venvs/lora/bin/python}
VLLM_PYTHON=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
RUNS=${RUNS:-runs/lora_sft/alf}
BOOST=${BOOST:-runs/b2lr/alf/boost/lr09}   # its cache holds the thoughts; its group files give D and the policy form
DEMOS=data/alfworld_room_demos.json
ROOMS=(kitchen living_room bedroom bathroom)
Q0=(kitchen bedroom)
Q1=(bathroom living_room)
ALF_REVISION=${ALF_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}
SRV=(--max-logprobs "${TOPK:-20}" --dtype bfloat16
     --enable-prefix-caching --enable-prompt-tokens-details --max-model-len 32768 --max-num-batched-tokens "${BATCHED:-2048}"
     --gpu-memory-utilization "${UTIL24:-0.88}" --max-num-seqs 16)   # the settings of scripts/serve_vllm.sh alf2
export VLLM_USE_FLASHINFER_SAMPLER=0
LOGS=logs/lora_sft/alf
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T %Z')] $*" | tee -a "$LOGS/progress.txt"; }
up() { curl -sf -m 5 "localhost:$1/v1/models" > /dev/null; }
wait_up() { local t; for t in $(seq 1 120); do up "$1" && return 0; sleep 10; done; return 1; }
gpu_free() { [[ $(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 2000 ]]; }

gpu_queue() {   # gpu cmd room...: train or merge the rooms one after the other on that GPU
  local g=$1 cmd=$2; shift 2
  for r in "$@"; do
    say "start $cmd $r (GPU $g)"
    if env CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONUNBUFFERED=1 \
         "$PYL" ver1/lora_sft.py "$cmd" --group "$r" --out "$RUNS" > "$LOGS/${cmd}_$r.log" 2>&1
    then say "done  $cmd $r: $(tail -n 1 "$LOGS/${cmd}_$r.log")"; else say "FAILED $cmd $r (see $LOGS/${cmd}_$r.log)"; return 1; fi
  done
}

eval_room() {   # gpu port room shards: serve the room's merged model, evaluate its test tasks, stop the server
  local g=$1 port=$2 r=$3 n=$4 m spid s pids=() rfail=0
  m=$ROOT/$RUNS/lora/sft/$r/merged
  [[ -f $m/merge.json ]] || { say "no merged model of $r (phase merge)"; return 1; }
  if up "$port"; then say "vLLM :$port is already up: stop it first (PID), it has to serve lora_sft_$r"; return 1; fi
  gpu_free "$g" || { say "GPU $g is in use: not serving lora_sft_$r"; return 1; }
  mkdir -p "$RUNS/ref/$r"
  cp "$BOOST/$r.json" "$RUNS/ref/$r/$r.json"   # D, prompt mode and policy form of the boosting run: evaluate.py takes this room only
  CUDA_VISIBLE_DEVICES=$g nohup "$VLLM_PYTHON" scripts/vllm_serve_prompt_cache.py --model "$m" --served-model-name "lora_sft_$r" \
    "${SRV[@]}" --port "$port" > "$LOGS/vllm_$r.log" 2>&1 &
  spid=$!
  wait_up "$port" || { say "vLLM :$port (lora_sft_$r) did not come up ($LOGS/vllm_$r.log)"; kill -TERM "$spid" 2>/dev/null; return 1; }
  say "vLLM :$port up (lora_sft_$r, pid $spid), eval $r in $n shards"
  for s in $(seq 0 $((n - 1))); do
    ( env BOOST_MODEL="lora_sft_$r" PYTHONUNBUFFERED=1 "$PY" ver1/evaluate.py --env alfworld --boost "$RUNS/ref/$r" --demos "$DEMOS" \
        --arm fewshot --policy think --port "$port" --out "$RUNS/eval" --shard "$s/$n" > "$LOGS/eval_${r}_$s.log" 2>&1 ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rfail=1; done
  [[ $rfail == 0 ]] && say "done  eval $r" || say "NOT COMPLETE eval $r (see $LOGS/eval_${r}_*.log)"
  kill -TERM "$spid" 2>/dev/null || true   # the server this phase started, by PID
  wait "$spid" 2>/dev/null || true
  for t in $(seq 1 60); do gpu_free "$g" && break; sleep 5; done
  return $rfail
}

for ph in "${PHASES[@]}"; do
  case $ph in
    samples)
      for r in "${ROOMS[@]}"; do
        "$PY" -c "import json,sys; d=json.load(open('$BOOST/$r.json')); sys.exit(d['status'] != 'complete')" \
          || { say "$BOOST/$r.json is not complete: the boosting run must finish first"; exit 1; }
      done
      env BOOST_MODEL=qwen3-8b PYTHONUNBUFFERED=1 "$PY" ver1/lora_sft.py samples --env alfworld --demos "$DEMOS" \
        --cache "$BOOST/cache.sqlite" --out "$RUNS" --port 8004 > "$LOGS/samples.log" 2>&1 \
        && say "done  samples: $(grep -c samples "$LOGS/samples.log") rooms" || { say "FAILED samples ($LOGS/samples.log)"; exit 1; }
      grep -h "samples (" "$LOGS/samples.log" | tee -a "$LOGS/progress.txt" ;;
    train|merge)
      for g in 0 1; do gpu_free "$g" || { say "GPU $g is in use: stop the 8B server on it first (PID)"; exit 1; }; done
      say "START $ph"
      gpu_queue 0 "$ph" "${Q0[@]}" & a=$!
      gpu_queue 1 "$ph" "${Q1[@]}" & b=$!
      fail=0; wait $a || fail=1; wait $b || fail=1
      [[ $fail == 0 ]] && say "COMPLETE $ph" || { say "NOT COMPLETE $ph"; exit 1; } ;;
    eval)
      say "START eval (merged adapters)"
      ( eval_room 0 8004 kitchen 4 ) & a=$!
      ( eval_room 1 8006 living_room 2 && eval_room 1 8006 bedroom 2 && eval_room 1 8006 bathroom 2 ) & b=$!
      fail=0; wait $a || fail=1; wait $b || fail=1
      [[ $fail == 0 ]] && say "COMPLETE eval" || { say "NOT COMPLETE eval"; exit 1; } ;;
    serve)
      if up 8004 || up 8006; then say "a server is already up on :8004 or :8006"; else
        scripts/serve_vllm.sh alf2
        wait_up 8004 && wait_up 8006 && say "base 8B up on :8004 and :8006" || { say "the base 8B did not come up (vllm_alf*.log)"; exit 1; }
      fi ;;
    export)
      "$PY" - "$RUNS" "$(git rev-parse --short HEAD)" <<'PYEOF'
import glob, json, os, sys
runs, rev = sys.argv[1], sys.argv[2]
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
out = dict(server='s5090', git=rev, method='lora_sft',
           setting='ALFWorld: one LoRA adapter per room trained on the 3 boosting demonstrations, the expert action after each '
                   'of the 8 sampled thoughts of the b2lr run (ver1/lora_sft.py), merged into the bf16 base and evaluated '
                   'with the fewshot policy (one T = 0 thought, 3 demonstrations in the prompt)',
           samples={}, train={}, tasks={})
for r in rooms:
    s = json.load(open(f'{runs}/samples/{r}.json'))
    out['samples'][r] = {k: v for k, v in s.items() if k != 'samples'}
    t = json.load(open(f'{runs}/lora/sft/{r}/train.json'))
    m = f'{runs}/lora/sft/{r}/merged/merge.json'
    out['train'][r] = dict(t, merge=json.load(open(m)) if os.path.exists(m) else None)
for f in sorted(glob.glob(f'{runs}/eval/fewshot/task_*.json')):
    d = json.load(open(f))
    out['tasks'].setdefault(d['group'], []).append(dict(index=d['index'], task_type=d['task_type'], success=d['success'],
                                                        steps=len(d['steps']), seconds=d.get('elapsed_seconds')))
os.makedirs('docs/results', exist_ok=True)
json.dump(out, open('docs/results/lora_sft_alf_s5090.json', 'w'))
print('wrote docs/results/lora_sft_alf_s5090.json')
PYEOF
      ;;
    status)
      for r in "${ROOMS[@]}"; do
        f=$RUNS/lora/sft/$r/train.json
        [[ -f $f ]] && "$PY" -c "import json; d=json.load(open('$f')); print('$r', d['samples'], 'samples, train', d['train_seconds'], 's, NLL', round(d['nll_before'],3), '->', round(d['nll_after'],3))" || echo "$r: not trained"
        n=$(grep -l "\"group\": \"$r\"" "$RUNS"/eval/fewshot/task_*.json 2>/dev/null | wc -l)
        w=$(grep -l "\"group\": \"$r\"" "$RUNS"/eval/fewshot/task_*.json 2>/dev/null | xargs -r grep -l '"success": true' | wc -l)
        echo "  eval $r: $w / $n tasks done succeeded"
      done ;;
    *) echo "unknown phase $ph" >&2; exit 1 ;;
  esac
done
