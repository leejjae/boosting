#!/usr/bin/env bash
# rl3 on ALFWorld (GUIDE_rl3.md): the actor of rl2 (pi_bar: 8 sampled thoughts for our method, the ReAct actor for the
# baselines), 3 batches of rollouts on the same 12 training instructions, every method learns from its own batches (the
# first batch is rl2's stored pi_bar batch, data/alf_rollouts_pibar_v2.json, shared).
#
#   scripts/run_rl3.sh <server> [phase ...]
#
#   server  vLLM (scripts/serve_vllm.sh)               jobs
#   a3090   alf4: 8B :8004 :8006 :8012 :8014           ours kitchen (train + arms rl3, rl3_prompt);  JitRL 4 rooms
#   b3090   alf4: 8B :8004 :8006 :8012 :8014 + embed   ours living_room, bedroom;                    ReasoningBank 4 rooms
#   r4090   alf2: 8B :8004 :8006                       ours bathroom;                                AWM, ACE 4 rooms
#   s5090   (8B stopped)                               LoRA: scripts/run_lora3.sh
#
#   phase   check    served model / bf16 / KV of every port, embedding server (b3090), data, venv (changes nothing)
#           serve    start this server's 8B vLLM (and the embedding server on b3090) if they are not up
#           smoke    ours: bathroom round 1 on a copy (runs/rl3_smoke); one task of each arm; every baseline: one
#                    training attempt and one test task (bathroom)
#           all      (default) check, then every job of this server; progress in logs/rl3/<server>/progress.txt
#           status   training successes by round and finished tasks per job
#           summary  success counts per job and room
#           export   docs/results/rl3_<server>.json
#
# Environment: PY=/workspace/venvs/jitrl/bin/python  RUNS=runs/rl3  PROCS=4 (rollout processes of one room)
# SHARDS=2 (evaluation processes per room and arm; SHARDS_K=4 for the kitchen)  WORKERS=16 (cells in flight in boosting)
set -euo pipefail
SERVER=${1:?usage: scripts/run_rl3.sh a3090|b3090|r4090 [phase ...]}
shift
PHASES=("${@:-all}")
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
VLLM_PYTHON=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
RUNS=${RUNS:-runs/rl3}
PROCS=${PROCS:-4}
SHARDS=${SHARDS:-2}
SHARDS_K=${SHARDS_K:-4}
WORKERS=${WORKERS:-16}
MODEL=qwen3-8b
EMBED_PORT=${EMBED_PORT:-8010}
export EMBED_URL=http://localhost:$EMBED_PORT
ROLL1=data/alf_rollouts_pibar_v2.json
ROLL1_SHA=${ROLL1_SHA:-286e55dd3bac80dc54c2efcdb3bf7b66f2eda55fd3208b4de27aa2f4309870b7}
DEMOS=data/alfworld_room_demos.json
ALL_ROOMS=(kitchen living_room bedroom bathroom)
ARMS=(rl3 rl3_prompt)
MIN_KV=32768

case "$SERVER" in
  a3090) SERVE=alf4; PORTS=(8004 8006 8012 8014); OURS=(kitchen);             BASES=(jitrl) ;;
  b3090) SERVE=alf4; PORTS=(8004 8006 8012 8014); OURS=(living_room bedroom); BASES=(reasoningbank) ;;
  r4090) SERVE=alf2; PORTS=(8004 8006);           OURS=(bathroom);            BASES=(awm ace) ;;
  *) echo "unknown server: $SERVER" >&2; exit 1 ;;
esac
[[ -n ${PORTS_OVERRIDE:-} ]] && read -r -a PORTS <<< "$PORTS_OVERRIDE"
uses_rb() { [[ " ${BASES[*]:-} " == *" reasoningbank "* ]]; }
port_of() { echo "${PORTS[$(( $1 % ${#PORTS[@]} ))]}"; }
room_index() { local i; for i in "${!ALL_ROOMS[@]}"; do [[ ${ALL_ROOMS[$i]} == "$1" ]] && echo "$i"; done; }
ENV=(env "BOOST_MODEL=$MODEL" PYTHONUNBUFFERED=1)

LOGS=${LOGS:-logs/rl3/$SERVER}
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T %Z')] $*" | tee -a "$LOGS/progress.txt"; }
job() {  # job <name> <command ...>: run it, log to $LOGS/<name>.log, report; the command's exit status
  local name=$1 rc=0; shift
  say "start $name"
  "$@" > "$LOGS/$name.log" 2>&1 || rc=$?
  if [[ $rc == 0 ]]; then say "done  $name"; else say "FAILED $name (see $LOGS/$name.log)"; fi
  return $rc
}
wait_all() {  # wait_all <pid ...>: 1 if any failed
  local fail=0 p
  for p in "$@"; do wait "$p" || fail=1; done
  return $fail
}
served_model() { curl -sf -m 5 "localhost:$1/v1/models" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true; }

phase_check() {
  local bad=0 p m f kv
  for p in "${PORTS[@]}"; do
    m=$(served_model "$p")
    [[ $m == "$MODEL" ]] && say "ok   vLLM :$p $m" || { say "MISSING/WRONG vLLM :$p (serves '${m:-nothing}', need $MODEL; phase serve)"; bad=1; }
  done
  for f in vllm_alf*.log; do
    [[ -f $f ]] || continue
    if grep -q "dtype=torch.float16" "$f"; then say "BROKEN $f: float16 server"; bad=1
    elif grep -q "dtype=torch.bfloat16" "$f"; then say "ok   $f bfloat16"; fi
    kv=$(grep -o "GPU KV cache size: [0-9,]* tokens" "$f" | tail -1 | tr -dc '0-9')
    if [[ -n $kv ]]; then (( kv >= MIN_KV )) && say "ok   $f KV cache $kv tokens" || { say "SMALL $f KV cache $kv"; bad=1; }; fi
  done
  if uses_rb; then
    curl -sf -m 5 "$EMBED_URL/health" > /dev/null && say "ok   embedding server :$EMBED_PORT" || { say "MISSING embedding server :$EMBED_PORT (phase serve)"; bad=1; }
  fi
  for f in "$ROLL1" "$DEMOS" data/alfworld_valid_unseen_134.json; do
    [[ -e $f ]] && say "ok   $f" || { say "MISSING $f"; bad=1; }
  done
  if [[ -n $ROLL1_SHA && -e $ROLL1 ]]; then
    [[ $(sha256sum "$ROLL1" | cut -d' ' -f1) == "$ROLL1_SHA" ]] && say "ok   $ROLL1 sha256 ${ROLL1_SHA:0:16}" || { say "CHANGED $ROLL1"; bad=1; }
  fi
  [[ -d ${ALFWORLD_DATA:-/workspace/alfworld_data} ]] && say "ok   ALFWORLD_DATA" || { say "MISSING ALFWORLD_DATA"; bad=1; }
  "$PY" -c 'import sys; sys.path.insert(0, "."); sys.path.insert(1, "ver1"); import alfworld, baselines.run, rl3' 2>/dev/null \
    && say "ok   $PY (alfworld, baselines, rl3)" || { say "BROKEN $PY imports"; bad=1; }
  [[ $bad == 0 ]] && say "check passed ($SERVER: ours ${OURS[*]:-none}, baselines ${BASES[*]:-none}, ports ${PORTS[*]})" || { say "check FAILED"; return 1; }
}

phase_serve() {
  if uses_rb && ! curl -sf -m 5 "$EMBED_URL/health" > /dev/null; then
    CUDA_VISIBLE_DEVICES= nohup "$VLLM_PYTHON" baselines/embed_server.py --port "$EMBED_PORT" --threads 8 > embed_server.log 2>&1 &
    local t; for t in $(seq 1 90); do curl -sf -m 5 "$EMBED_URL/health" > /dev/null && break; sleep 10; done
    curl -sf -m 5 "$EMBED_URL/health" > /dev/null || { say "embedding server did not come up"; return 1; }
    say "embedding server :$EMBED_PORT up"
  fi
  local p t up=1
  for p in "${PORTS[@]}"; do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null || up=0; done
  if [[ $up == 1 ]]; then say "vLLM already up on ${PORTS[*]}"; return 0; fi
  TOPK=${TOPK:-20} scripts/serve_vllm.sh "$SERVE"
  for p in "${PORTS[@]}"; do
    for t in $(seq 1 120); do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null && break; sleep 10; done
    curl -sf -m 5 "localhost:$p/v1/models" > /dev/null || { say "vLLM :$p did not come up (see vllm_alf*.log)"; return 1; }
    say "vLLM :$p up ($(served_model "$p"))"
  done
}

ports_from() {  # ports_from <offset>: all ports, rotated by offset (spreads the rooms of one server)
  local o=$1 i out=()
  for i in "${!PORTS[@]}"; do out+=("$(port_of $((i + o)))"); done
  echo "${out[*]}"
}

base_job() {  # base_job <method> <room> <port> <out> [--limit 1 --train_attempts 1 --train_rounds 1]
  local m=$1 r=$2 p=$3 out=$4; shift 4
  local extra=(); [[ $m == jitrl ]] && extra=(--policy think)
  "${ENV[@]}" "$PY" -m baselines.run --env alfworld --method "$m" --group "$r" --demos "$DEMOS" --K 3 --eval_demos none \
    --train_rollouts "$ROLL1" --train_rounds 3 "${extra[@]}" --port "$p" --out "$out" "$@"
}

eval_arm() {  # eval_arm <arm> <room> <runs> [--limit 1]: the shards of one arm in one room, in parallel
  local a=$1 r=$2 runs=$3; shift 3
  local n=$SHARDS s pids=() ri
  [[ $r == kitchen ]] && n=$SHARDS_K
  [[ " $* " == *" --limit "* ]] && n=1
  ri=$(room_index "$r")
  for s in $(seq 0 $((n - 1))); do
    job "eval_${a}_${r}_$s" "${ENV[@]}" "$PY" ver1/rl3.py eval --room "$r" --arm "$a" --shard "$s/$n" \
      --port "$(port_of $((ri + s)))" --out "$runs" "$@" &
    pids+=($!)
  done
  wait_all "${pids[@]}"
}

ours_lane() {  # ours_lane <room> <runs>: the 3 rounds (+ the counted batch), then the arms
  local r=$1 runs=$2 a fail=0 ri
  ri=$(room_index "$r")
  # shellcheck disable=SC2046
  job "train_$r" "${ENV[@]}" "$PY" ver1/rl3.py train --room "$r" --out "$runs" --ports $(ports_from "$ri") --procs "$PROCS" \
    --workers "$WORKERS" || return 1
  for a in "${ARMS[@]}"; do eval_arm "$a" "$r" "$runs" || fail=1; done
  return $fail
}

base_lane() {  # base_lane <method> <offset>: the method room after room (each room: 3 batches, the counted one, 1 test stream)
  local m=$1 o=$2 r fail=0 i=0
  for r in "${ALL_ROOMS[@]}"; do
    job "base_${m}_$r" base_job "$m" "$r" "$(port_of $((o + i)))" "$RUNS/base" || fail=1
    i=$((i + 1))
  done
  return $fail
}

phase_jobs() {
  local pids=() fail=0 r m i=0
  for r in "${OURS[@]}"; do ours_lane "$r" "$RUNS" & pids+=($!); done
  for m in "${BASES[@]}"; do base_lane "$m" "$i" & pids+=($!); i=$((i + 1)); done
  wait_all "${pids[@]}" || fail=1
  return $fail
}

phase_smoke() {  # runs/rl3_smoke: ours bathroom round 1 and one task per arm; every baseline 1 training attempt + 1 task
  local runs=runs/rl3_smoke a m i=0 fail=0 pids=()
  mkdir -p "$runs"
  job smoke_boost_bathroom "${ENV[@]}" "$PY" ver1/rl3.py boost --room bathroom --round 1 --out "$runs" --ports "${PORTS[@]}" \
    --workers "$WORKERS" || fail=1
  for a in "${ARMS[@]}"; do eval_arm "$a" bathroom "$runs" --limit 1 & pids+=($!); done
  for m in "${BASES[@]}"; do
    job "smoke_base_$m" base_job "$m" bathroom "$(port_of $i)" "$runs/base" --limit 1 --train_rounds 1 --train_attempts 1 & pids+=($!)
    i=$((i + 1))
  done
  wait_all "${pids[@]}" || fail=1
  "$PY" ver1/rl3.py report --out "$runs" | tee -a "$LOGS/progress.txt"
  return $fail
}

phase_status() {
  "$PY" ver1/rl3.py report --out "$RUNS" | grep -v '^  ' || true
  "$PY" - "$RUNS" "${BASES[*]:-}" <<'PYEOF'
import glob, json, os, sys
runs, bases = sys.argv[1], sys.argv[2].split()
for m in bases:
    for r in ['kitchen', 'living_room', 'bedroom', 'bathroom']:
        tr = [json.load(open(f))['successes'] for f in sorted(glob.glob(f'{runs}/base/{m}/{r}/train_r*.json'))]
        print(f"base {m} {r}: training successes by batch {tr}, test tasks {len(glob.glob(f'{runs}/base/{m}/{r}/task_*.json'))}")
PYEOF
}

phase_summary() {
  phase_status
  "$PY" - "$RUNS" "${BASES[*]:-}" <<'PYEOF'
import glob, json, sys
runs, bases = sys.argv[1], sys.argv[2].split()
for m in bases:
    fs = glob.glob(f'{runs}/base/{m}/*/task_*.json')
    print(f"base {m:14s} {sum(json.load(open(x))['success'] for x in fs)}/{len(fs)}")
PYEOF
}

phase_export() {
  "$PY" - "$RUNS" "$SERVER" "${OURS[*]:-}" "${BASES[*]:-}" "$(git rev-parse --short HEAD)" <<'PYEOF'
import glob, json, os, sys
runs, server, ours, bases, rev = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4].split(), sys.argv[5]
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
out = dict(server=server, git=rev, setting='ALFWorld rl3: actor of rl2 (pi_bar 8 thoughts / ReAct for the baselines), 3 batches x '
           '(3 instructions x 8 attempts) per room, batch 1 shared (data/alf_rollouts_pibar_v2.json), no demos in the prompt, clip 0.5',
           methods={}, boost={}, train={})
def tasks(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        rows.append(dict(index=d['index'], task_type=d['task_type'], success=d['success'], steps=len(d['steps']),
                         seconds=d.get('elapsed_seconds'), llm=d.get('llm')))
    return rows
for a in sorted(os.listdir(f'{runs}/eval')) if os.path.isdir(f'{runs}/eval') else []:
    out['methods'][a] = {r: dict(tasks=tasks(f'{runs}/eval/{a}/{r}/task_*.json')) for r in rooms}
for r in ours:
    f = f'{runs}/boost/{r}.json'
    if os.path.exists(f):
        b = json.load(open(f))
        for x in b['rounds']:
            for s in x['steps']:  # the teacher's full prompt and analyses stay in runs/ (large)
                s.pop('prompt', None)
                s.pop('analyses', None)
        out['boost'][r] = b
    t = f'{runs}/boost/{r}_train.json'
    if os.path.exists(t):
        out['train'][r] = json.load(open(t))
for m in bases:
    out['methods'][m] = {}
    for r in rooms:
        tr = []
        for f in sorted(glob.glob(f'{runs}/base/{m}/{r}/train_r*.json')):
            d = json.load(open(f))
            tr.append(dict(batch=d['batch'], learned=d['learned'], successes=d['successes'], roll_seconds=d.get('roll_seconds'),
                           seconds=d['elapsed_seconds']))
        out['methods'][m][r] = dict(tasks=tasks(f'{runs}/base/{m}/{r}/task_*.json'), train=tr)
os.makedirs('docs/results', exist_ok=True)
json.dump(out, open(f'docs/results/rl3_{server}.json', 'w'))
print(f'wrote docs/results/rl3_{server}.json')
PYEOF
}

for ph in "${PHASES[@]}"; do
  case $ph in
    check) phase_check ;;
    serve) phase_serve ;;
    smoke) if phase_check && phase_smoke; then say "smoke passed"; else say "smoke FAILED"; exit 1; fi ;;
    all) say "START $SERVER rl3 (git $(git rev-parse --short HEAD))"
         if phase_check && phase_jobs; then say "COMPLETE $SERVER rl3"; else say "NOT COMPLETE $SERVER rl3"; fi ;;
    status) phase_status ;;
    summary) phase_summary ;;
    export) phase_export ;;
    *) echo "unknown phase $ph" >&2; exit 1 ;;
  esac
done
