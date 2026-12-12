#!/usr/bin/env bash
# ALFWorld, rollout-only setting: per room the 3 instructions of D (pool[:3]) x 8 attempts sampled from pi_bar
# (data/alf_rollouts_pibar.json). Every method learns from exactly these 24 episodes per room, nobody has expert
# demonstrations in the prompt, and every method solves the 134 valid_unseen tasks once. See GUIDE_rl_room.md.
#
#   scripts/run_rl_room.sh <server> [phase ...]
#
#   server  vLLM (scripts/serve_vllm.sh)               jobs
#   s5090   alf2: 8B :8004 :8006                       ours: boosting per room (ver1/rl_room.py boost), then arm rl
#   r4090   alf2: 8B :8004 :8006                       arm pibar (pi_bar alone, the reference of rl), baseline react
#   a3090   alf4: 8B :8004 :8006 :8012 :8014           baselines awm, ace
#   b3090   alf4: 8B :8004 :8006 :8012 :8014 + embed   baselines jitrl (--policy think), reasoningbank
#
#   phase   check    served model / bf16 / KV of every port, embedding server (b3090), data, venv (changes nothing)
#           serve    start this server's 8B vLLM (and the embedding server on b3090) if they are not up
#           smoke    one task of every job of this server (runs/rl_room_smoke; s5090: 1 boosting round of one room)
#           all      (default) check, then every job of this server; progress in logs/rl_room/<server>/progress.txt
#           status   finished tasks per job
#           summary  success counts per job and room
#           export   docs/results/rl_room_<server>.json
#
# Environment: PY=/workspace/venvs/jitrl/bin/python  RUNS=runs/rl_room  SHARDS=2 (processes per room for our arms)
set -euo pipefail
SERVER=${1:?usage: scripts/run_rl_room.sh s5090|r4090|a3090|b3090 [phase ...]}
shift
PHASES=("${@:-all}")
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
VLLM_PYTHON=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
RUNS=${RUNS:-runs/rl_room}
SHARDS=${SHARDS:-2}
MODEL=qwen3-8b
EMBED_PORT=${EMBED_PORT:-8010}
export EMBED_URL=http://localhost:$EMBED_PORT
ROLL=data/alf_rollouts_pibar.json
DEMOS=data/alfworld_room_demos.json
ROOMS=(kitchen living_room bedroom bathroom)
MIN_KV=32768

case "$SERVER" in
  s5090) SERVE=alf2; PORTS=(8004 8006); ARMS=(rl);    BASES=() ;;
  r4090) SERVE=alf2; PORTS=(8004 8006); ARMS=(pibar); BASES=(react) ;;
  a3090) SERVE=alf4; PORTS=(8004 8006 8012 8014); ARMS=(); BASES=(awm ace) ;;
  b3090) SERVE=alf4; PORTS=(8004 8006 8012 8014); ARMS=(); BASES=(jitrl reasoningbank) ;;
  *) echo "unknown server: $SERVER" >&2; exit 1 ;;
esac
uses_rb() { [[ " ${BASES[*]} " == *" reasoningbank "* ]]; }
port_of() { echo "${PORTS[$(( $1 % ${#PORTS[@]} ))]}"; }
ENV=(env "BOOST_MODEL=$MODEL" PYTHONUNBUFFERED=1)

LOGS=logs/rl_room/$SERVER
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T %Z')] $*" | tee -a "$LOGS/progress.txt"; }
PIDS=(); NAMES=()
bg() { local name=$1; shift; say "start $name"; "$@" > "$LOGS/$name.log" 2>&1 & PIDS+=($!); NAMES+=("$name"); }
join() {
  local fail=0 i
  for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then say "done  ${NAMES[$i]}"; else say "FAILED ${NAMES[$i]} (see $LOGS/${NAMES[$i]}.log)"; fail=1; fi
  done
  PIDS=(); NAMES=()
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
  say "data $ROLL sha256 $(sha256sum "$ROLL" | cut -c1-16)"
  [[ -d ${ALFWORLD_DATA:-/workspace/alfworld_data} ]] && say "ok   ALFWORLD_DATA" || { say "MISSING ALFWORLD_DATA"; bad=1; }
  "$PY" -c 'import alfworld, numpy' 2>/dev/null && say "ok   $PY (alfworld)" || { say "BROKEN $PY"; bad=1; }
  "$PY" -c 'import sys; sys.path.insert(0, "."); import baselines.run, baselines.methods' 2>/dev/null && say "ok   baselines import" || { say "BROKEN baselines import"; bad=1; }
  [[ $bad == 0 ]] && say "check passed ($SERVER: arms ${ARMS[*]:-none}, baselines ${BASES[*]:-none}, ports ${PORTS[*]})" || { say "check FAILED"; return 1; }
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

base_job() {  # base_job <method> <room> <port> <out> [--limit 1]
  local m=$1 r=$2 p=$3 out=$4; shift 4
  local extra=(); [[ $m == jitrl ]] && extra=(--policy think)
  "${ENV[@]}" "$PY" -m baselines.run --env alfworld --method "$m" --group "$r" --demos "$DEMOS" --K 3 --eval_demos none \
    --warm_rollouts "$ROLL" "${extra[@]}" --port "$p" --out "$out" "$@"
}

phase_jobs() {  # phase_jobs <runs dir> [smoke]
  local runs=$1 smoke=${2:-} n=0 r m a s lim=()
  [[ -n $smoke ]] && lim=(--limit 1)
  if [[ " ${ARMS[*]:-} " == *" rl "* ]]; then  # ours: boosting first (one process per room), then the rl arm
    for r in "${ROOMS[@]}"; do
      [[ -n $smoke && $r != bathroom ]] && continue
      bg "boost_$r" "${ENV[@]}" "$PY" ver1/rl_room.py boost --room "$r" --port "$(port_of $n)" --out "$runs" \
         $([[ -n $smoke ]] && echo --rounds 1); n=$((n + 1))
    done
    join || return 1
  fi
  for a in "${ARMS[@]}"; do
    for r in "${ROOMS[@]}"; do
      [[ -n $smoke && $r != bathroom ]] && continue
      for s in $(seq 0 $((SHARDS - 1))); do
        [[ -n $smoke && $s != 0 ]] && continue
        bg "eval_${a}_${r}_$s" "${ENV[@]}" "$PY" ver1/rl_room.py eval --room "$r" --arm "$a" --shard "$s/$SHARDS" \
           --port "$(port_of $n)" --out "$runs" "${lim[@]}"; n=$((n + 1))
      done
    done
  done
  for m in "${BASES[@]}"; do
    for r in "${ROOMS[@]}"; do
      [[ -n $smoke && $r != bathroom ]] && continue
      bg "base_${m}_$r" base_job "$m" "$r" "$(port_of $n)" "$runs/base" "${lim[@]}"; n=$((n + 1))
    done
  done
  join
}

phase_status() {
  "$PY" - "$RUNS" "${ARMS[*]:-}" "${BASES[*]:-}" <<'EOF'
import glob, json, sys
runs, arms, bases = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
plan = json.load(open('data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen_all']
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
n = {r: sum(t['room_type'] == r for t in plan) for r in rooms}
for r in rooms:
    f = f'{runs}/boost/{r}.json'
    if 'rl' in arms:
        print(f'boost {r}: ' + (f"alphas {[round(a, 3) for a in json.load(open(f))['alphas']]}" if glob.glob(f) else 'not done'))
for kind, names in (('eval', arms), ('base', bases)):
    for m in names:
        cells = [f"{r} {len(glob.glob(f'{runs}/{kind}/{m}/{r}/task_*.json'))}/{n[r]}" for r in rooms]
        print(f'{kind} {m}: ' + ', '.join(cells))
EOF
}

phase_summary() {
  "$PY" - "$RUNS" "${ARMS[*]:-}" "${BASES[*]:-}" <<'EOF'
import glob, json, sys
runs, arms, bases = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
for kind, names in (('eval', arms), ('base', bases)):
    for m in names:
        tot, cells = [0, 0], []
        for r in rooms:
            fs = glob.glob(f'{runs}/{kind}/{m}/{r}/task_*.json')
            s = sum(json.load(open(x))['success'] for x in fs)
            tot[0] += s; tot[1] += len(fs)
            cells.append(f'{r} {s}/{len(fs)}')
        print(f'{m:14s} {tot[0]}/{tot[1]}  | ' + ', '.join(cells))
EOF
}

phase_export() {
  "$PY" - "$RUNS" "$SERVER" "${ARMS[*]:-}" "${BASES[*]:-}" "$(git rev-parse --short HEAD)" <<'EOF'
import glob, json, os, sys
runs, server, arms, bases, rev = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4].split(), sys.argv[5]
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
out = dict(server=server, git=rev, setting='ALFWorld rollout-only: 3 instructions x 8 pi_bar attempts per room (data/alf_rollouts_pibar.json), no demos in the prompt', methods={})
for kind, names in (('eval', arms), ('base', bases)):
    for m in names:
        res = {}
        for r in rooms:
            rows = []
            for f in sorted(glob.glob(f'{runs}/{kind}/{m}/{r}/task_*.json')):
                d = json.load(open(f))
                rows.append(dict(index=d['index'], task_type=d['task_type'], success=d['success'], steps=len(d['steps'])))
            ws = f'{runs}/{kind}/{m}/{r}/warm_start.json'
            res[r] = dict(tasks=rows, warm_start=(lambda w: dict(log=w['log'], seconds=w['elapsed_seconds']))(json.load(open(ws))) if os.path.exists(ws) else None)
        out['methods'][m] = res
if 'rl' in arms:
    out['boost'] = {r: json.load(open(f'{runs}/boost/{r}.json')) for r in rooms if os.path.exists(f'{runs}/boost/{r}.json')}
os.makedirs('docs/results', exist_ok=True)
json.dump(out, open(f'docs/results/rl_room_{server}.json', 'w'))
print(f'wrote docs/results/rl_room_{server}.json')
EOF
}

for ph in "${PHASES[@]}"; do
  case $ph in
    check) phase_check ;;
    serve) phase_serve ;;
    smoke) phase_check && phase_jobs runs/rl_room_smoke smoke && say "smoke passed" ;;
    all) say "START $SERVER rl_room (git $(git rev-parse --short HEAD))"
         if phase_check && phase_jobs "$RUNS"; then say "COMPLETE $SERVER rl_room"; else say "NOT COMPLETE $SERVER rl_room"; fi ;;
    status) phase_status ;;
    summary) phase_summary ;;
    export) phase_export ;;
    *) echo "unknown phase $ph" >&2; exit 1 ;;
  esac
done
