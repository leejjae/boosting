#!/usr/bin/env bash
# rl2 on ALFWorld (GUIDE_rl2.md): Setting 2 boosting with one feedback per instruction (ver1/rl2.py), four variants, and
# the baselines of the kitchen again (its rollouts changed). Every method learns from data/alf_rollouts_pibar_v2.json
# (per room 3 instructions x 8 pi_bar attempts, each instruction with a success), nobody has expert demonstrations in
# the prompt, and every method solves the 134 valid_unseen tasks once.
#
#   scripts/run_rl2.sh <server> [phase ...]
#
#   server  vLLM (scripts/serve_vllm.sh)               jobs: one variant per server, boosting of the 4 rooms then its arms
#   s5090   alf2: 8B :8004 :8006                       main (kitchen boosting first, alone: it is timed), arms main,
#                                                      main_prompt; main_r1 is the separate phase `late`
#   a3090   alf4: 8B :8004 :8006 :8012 :8014           own, arm own;  baselines awm, ace (kitchen)
#   b3090   alf4: 8B :8004 :8006 :8012 :8014 + embed   c1, arm c1;    baselines jitrl (--policy think), reasoningbank (kitchen)
#   r4090   alf2: 8B :8004 :8006                       t4, arm t4;    arms pibar1, pibar4 (no lesson, 1 / 4 thoughts)
#
#   phase   check    served model / bf16 / KV of every port, embedding server (b3090), data, venv (changes nothing)
#           serve    start this server's 8B vLLM (and the embedding server on b3090) if they are not up
#           smoke    bathroom boosting, 1 round (fills the real run's cache), then one task of every job (runs/rl2_smoke)
#           all      (default) check, then every job of this server; progress in logs/rl2/<server>/progress.txt
#           solo     s5090: only the kitchen boosting (PORTS_OVERRIDE=8004: on one GPU, while the other one is busy)
#           late     s5090: arm main_r1 (after `all`)
#           status   boosting results and finished tasks per job
#           summary  success counts per job and room
#           export   docs/results/rl2_<server>.json
#
# Environment: PY=/workspace/venvs/jitrl/bin/python  RUNS=runs/rl2  SHARDS=2 (processes per room and arm; SHARDS_K=4 for
# the kitchen)  WORKERS=32 (cells in flight of one boosting process)  PORTS_OVERRIDE="8004" (use only these ports).
# A file runs/rl2/handover/<arm>_<room>_<i>of<n> makes this script skip that shard (it was given to another server).
set -euo pipefail
SERVER=${1:?usage: scripts/run_rl2.sh s5090|r4090|a3090|b3090 [phase ...]}
shift
PHASES=("${@:-all}")
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
VLLM_PYTHON=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
RUNS=${RUNS:-runs/rl2}
SHARDS=${SHARDS:-2}
SHARDS_K=${SHARDS_K:-4}
WORKERS=${WORKERS:-32}
MODEL=qwen3-8b
EMBED_PORT=${EMBED_PORT:-8010}
export EMBED_URL=http://localhost:$EMBED_PORT
ROLL=data/alf_rollouts_pibar_v2.json
ROLL_SHA=286e55dd3bac80dc54c2efcdb3bf7b66f2eda55fd3208b4de27aa2f4309870b7
DEMOS=data/alfworld_room_demos.json
ROOMS=(kitchen living_room bedroom bathroom)
MIN_KV=32768

case "$SERVER" in
  s5090) SERVE=alf2; PORTS=(8004 8006);           VARIANT=main; ARMS=(main main_prompt); LATE=(main_r1); CTRL=();              BASES=();                    SOLO=kitchen ;;
  r4090) SERVE=alf2; PORTS=(8004 8006);           VARIANT=t4;   ARMS=(t4);               LATE=();        CTRL=(pibar1 pibar4); BASES=();                    SOLO= ;;
  a3090) SERVE=alf4; PORTS=(8004 8006 8012 8014); VARIANT=own;  ARMS=(own);              LATE=();        CTRL=();              BASES=(awm ace);             SOLO= ;;
  b3090) SERVE=alf4; PORTS=(8004 8006 8012 8014); VARIANT=c1;   ARMS=(c1);               LATE=();        CTRL=();              BASES=(jitrl reasoningbank); SOLO= ;;
  *) echo "unknown server: $SERVER" >&2; exit 1 ;;
esac
[[ -n ${PORTS_OVERRIDE:-} ]] && read -r -a PORTS <<< "$PORTS_OVERRIDE"
ALL_ARMS=("${ARMS[@]}" "${CTRL[@]}" "${LATE[@]}")
uses_rb() { [[ " ${BASES[*]:-} " == *" reasoningbank "* ]]; }
port_of() { echo "${PORTS[$(( $1 % ${#PORTS[@]} ))]}"; }
room_index() { local i; for i in "${!ROOMS[@]}"; do [[ ${ROOMS[$i]} == "$1" ]] && echo "$i"; done; }
ENV=(env "BOOST_MODEL=$MODEL" PYTHONUNBUFFERED=1)

LOGS=${LOGS:-logs/rl2/$SERVER}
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
  for f in "$ROLL" "$DEMOS" data/alfworld_valid_unseen_134.json; do [[ -e $f ]] && say "ok   $f" || { say "MISSING $f"; bad=1; }; done
  if [[ $(sha256sum "$ROLL" | cut -d' ' -f1) == "$ROLL_SHA" ]]; then say "ok   $ROLL sha256 ${ROLL_SHA:0:16}"; else say "CHANGED $ROLL (sha256 $(sha256sum "$ROLL" | cut -c1-16), expected ${ROLL_SHA:0:16})"; bad=1; fi
  [[ -d ${ALFWORLD_DATA:-/workspace/alfworld_data} ]] && say "ok   ALFWORLD_DATA" || { say "MISSING ALFWORLD_DATA"; bad=1; }
  "$PY" -c 'import alfworld, numpy' 2>/dev/null && say "ok   $PY (alfworld)" || { say "BROKEN $PY"; bad=1; }
  "$PY" -c 'import sys; sys.path.insert(0, "."); sys.path.insert(1, "ver1"); import baselines.run, baselines.methods, rl2' 2>/dev/null && say "ok   imports (baselines, rl2)" || { say "BROKEN imports (baselines, rl2)"; bad=1; }
  [[ $bad == 0 ]] && say "check passed ($SERVER: variant $VARIANT, arms ${ALL_ARMS[*]}, baselines ${BASES[*]:-none}, ports ${PORTS[*]})" || { say "check FAILED"; return 1; }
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

base_job() {  # base_job <method> <port> <out> [--limit 1]: the kitchen stream of a baseline
  local m=$1 p=$2 out=$3; shift 3
  local extra=(); [[ $m == jitrl ]] && extra=(--policy think)
  "${ENV[@]}" "$PY" -m baselines.run --env alfworld --method "$m" --group kitchen --demos "$DEMOS" --K 3 --eval_demos none \
    --warm_rollouts "$ROLL" "${extra[@]}" --port "$p" --out "$out" "$@"
}

boost_job() {  # boost_job <room> <runs> [extra args]
  local r=$1 runs=$2; shift 2
  job "boost_${VARIANT}_$r" "${ENV[@]}" "$PY" ver1/rl2.py boost --room "$r" --variant "$VARIANT" --ports "${PORTS[@]}" \
    --workers "$WORKERS" --out "$runs" "$@"
}

eval_arm() {  # eval_arm <arm> <room> <runs> [--limit 1]: the shards of one arm in one room, in parallel
  local a=$1 r=$2 runs=$3; shift 3
  local n=$SHARDS s pids=() ri
  [[ $r == kitchen ]] && n=$SHARDS_K
  [[ " $* " == *" --limit "* ]] && n=1
  ri=$(room_index "$r")
  for s in $(seq 0 $((n - 1))); do
    if [[ -e $runs/handover/${a}_${r}_${s}of$n ]]; then say "skip  eval_${a}_${r}_$s (handed over)"; continue; fi
    job "eval_${a}_${r}_$s" "${ENV[@]}" "$PY" ver1/rl2.py eval --room "$r" --arm "$a" --shard "$s/$n" \
      --port "$(port_of $((ri + s)))" --out "$runs" "$@" &
    pids+=($!)
  done
  wait_all "${pids[@]}"
}

room_lane() {  # room_lane <room> <runs>: boosting of this server's variant in the room, then its arms there
  local r=$1 runs=$2 a fail=0
  boost_job "$r" "$runs" || return 1
  for a in "${ARMS[@]}"; do eval_arm "$a" "$r" "$runs" || fail=1; done
  return $fail
}

arm_all_rooms() {  # arm_all_rooms <arm> <runs>: one arm, room after room
  local a=$1 runs=$2 r fail=0
  for r in "${ROOMS[@]}"; do eval_arm "$a" "$r" "$runs" || fail=1; done
  return $fail
}

phase_jobs() {  # phase_jobs <runs dir>
  local runs=$1 pids=() fail=0 r m a i=0
  for m in "${BASES[@]}"; do job "base_${m}_kitchen" base_job "$m" "$(port_of $i)" "$runs/base" & pids+=($!); i=$((i + 1)); done
  for a in "${CTRL[@]}"; do arm_all_rooms "$a" "$runs" & pids+=($!); done
  if [[ -n $SOLO ]]; then boost_job "$SOLO" "$runs" || fail=1; fi   # alone on this server: its time is reported
  for r in "${ROOMS[@]}"; do room_lane "$r" "$runs" & pids+=($!); done
  wait_all "${pids[@]}" || fail=1
  return $fail
}

phase_late() {  # the arms that wait until everything else of this server is done
  local runs=$1 pids=() fail=0 r a
  for a in "${LATE[@]}"; do
    for r in "${ROOMS[@]}"; do eval_arm "$a" "$r" "$runs" & pids+=($!); done
    wait_all "${pids[@]}" || fail=1
    pids=()
  done
  return $fail
}

phase_smoke() {  # bathroom, 1 round (cache shared with the real run), then one task of every job
  local runs=runs/rl2_smoke a m i=0 fail=0 pids=()
  mkdir -p "$runs"
  boost_job bathroom "$runs" --rounds 1 --cache_dir "$RUNS" || return 1
  for a in "${ALL_ARMS[@]}"; do eval_arm "$a" bathroom "$runs" --limit 1 & pids+=($!); done
  for m in "${BASES[@]}"; do job "base_${m}_kitchen" base_job "$m" "$(port_of $i)" "$runs/base" --limit 1 & pids+=($!); i=$((i + 1)); done
  wait_all "${pids[@]}" || fail=1
  "$PY" ver1/rl2.py report --out "$runs" | tee -a "$LOGS/progress.txt"
  return $fail
}

phase_status() {
  "$PY" ver1/rl2.py report --out "$RUNS" | grep -v '^    ' || true
  "$PY" - "$RUNS" "${BASES[*]:-}" <<'PYEOF'
import glob, sys
runs, bases = sys.argv[1], sys.argv[2].split()
for m in bases:
    print(f"base {m}: kitchen {len(glob.glob(f'{runs}/base/{m}/kitchen/task_*.json'))}/77")
PYEOF
}

phase_summary() {
  "$PY" ver1/rl2.py report --out "$RUNS"
  "$PY" - "$RUNS" "${BASES[*]:-}" <<'PYEOF'
import glob, json, sys
runs, bases = sys.argv[1], sys.argv[2].split()
for m in bases:
    fs = glob.glob(f'{runs}/base/{m}/kitchen/task_*.json')
    print(f"base {m:14s} kitchen {sum(json.load(open(x))['success'] for x in fs)}/{len(fs)}")
PYEOF
}

phase_export() {
  "$PY" - "$RUNS" "$SERVER" "$VARIANT" "${ALL_ARMS[*]}" "${BASES[*]:-}" "$(git rev-parse --short HEAD)" <<'PYEOF'
import glob, json, os, sys
runs, server, variant, arms, bases, rev = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(), sys.argv[5].split(), sys.argv[6]
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
out = dict(server=server, git=rev, variant=variant,
           setting='ALFWorld rl2: 3 instructions x 8 pi_bar attempts per room (data/alf_rollouts_pibar_v2.json), no demos in the prompt',
           methods={}, boost={})
def tasks(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        rows.append(dict(index=d['index'], task_type=d['task_type'], success=d['success'], steps=len(d['steps']),
                         seconds=d.get('elapsed_seconds')))
    return rows
for m in arms:
    out['methods'][m] = {r: dict(tasks=tasks(f'{runs}/eval/{m}/{r}/task_*.json')) for r in rooms}
for m in bases:
    ws = f'{runs}/base/{m}/kitchen/warm_start.json'
    out['methods'][m] = dict(kitchen=dict(tasks=tasks(f'{runs}/base/{m}/kitchen/task_*.json'),
                                          warm_start=(lambda w: dict(log=w['log'], seconds=w['elapsed_seconds']))(json.load(open(ws))) if os.path.exists(ws) else None))
for r in rooms:
    f = f'{runs}/boost/{variant}/{r}.json'
    if os.path.exists(f):
        b = json.load(open(f))
        for s in b['steps']:  # the teacher's full prompt and analyses stay in runs/ (large)
            s.pop('prompt', None)
            s.pop('analyses', None)
        out['boost'][r] = b
os.makedirs('docs/results', exist_ok=True)
json.dump(out, open(f'docs/results/rl2_{server}.json', 'w'))
print(f'wrote docs/results/rl2_{server}.json')
PYEOF
}

for ph in "${PHASES[@]}"; do
  case $ph in
    check) phase_check ;;
    serve) phase_serve ;;
    smoke) if phase_check && phase_smoke; then say "smoke passed"; else say "smoke FAILED"; exit 1; fi ;;
    all) say "START $SERVER rl2 (git $(git rev-parse --short HEAD))"
         if phase_check && phase_jobs "$RUNS"; then say "COMPLETE $SERVER rl2"; else say "NOT COMPLETE $SERVER rl2"; fi ;;
    solo) [[ -n $SOLO ]] || { echo "no solo job on $SERVER" >&2; exit 1; }
          say "START $SERVER rl2 solo ($SOLO, ports ${PORTS[*]})"; phase_check && boost_job "$SOLO" "$RUNS" ;;
    late) say "START $SERVER rl2 late (${LATE[*]:-none})"
          if phase_check && phase_late "$RUNS"; then say "COMPLETE $SERVER rl2 late"; else say "NOT COMPLETE $SERVER rl2 late"; fi ;;
    status) phase_status ;;
    summary) phase_summary ;;
    export) phase_export ;;
    *) echo "unknown phase $ph" >&2; exit 1 ;;
  esac
done
