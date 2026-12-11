#!/usr/bin/env bash
# Revisions of boosting2 after the first four-server run (GUIDE_b2fix.md): ALFWorld only (Qwen3-8B), the conditions of
# the `main` config of scripts/run_b2.sh (ReAct form, N = 3 demonstrations in the prompt, B = 2, 10 rounds, one attempt
# per task). One config per server; every server also runs the few-shot arm, so each config is compared with the
# policy without feedbacks on the same server.
#
# Configs (ver1/boost2.py flags):
#   fix1      --score_unit step --alpha_sum_cap 1 --no_repick
#             the procedure defects only: the line search sees every step outside B_k, the coefficient sum stays <= 1,
#             no step is read twice
#   fix12     fix1 + --candidates 3 --adopt edge
#             a feedback is adopted only if, alone, it moves the first choice to the expert action on more scoring
#             steps than it moves it away; 3 candidates per round, the largest edge wins
#   fix12_s1  fix12 with --seed 1 (other feedbacks: how much a run of fix12 moves)
#   fix12nc   fix12 without the cap on the coefficient sum
#
#   server  vLLM (scripts/serve_vllm.sh)        config
#   s5090   alf2, 8B :8004 :8006                fix12
#   r4090   alf2, 8B :8004 :8006                fix12_s1
#   b3090   alf4, 8B :8004 :8006 :8012 :8014    fix1
#   a3090   alf4, 8B :8004 :8006 :8012 :8014    fix12nc
#
# Order on a server: the boosting (the rooms spread over the vLLM servers), then one worker per vLLM server takes the
# next unclaimed job: the ens arm in two halves (even / odd tasks), the held-out report, the few-shot arm.
# Finished work is skipped, so the same command resumes a stopped run.
#
# usage: scripts/run_b2fix.sh <s5090|a3090|b3090|r4090> [phase ...]     (default phase: all)
#   serve    start this server's vLLM if it is not up
#   check    model, bfloat16, data hashes, an ALFWorld game, the unit tests (changes nothing)
#   all      check, then this server's work
#   status   progress
#   summary  boosting, held-out and success tables (analysis/b2_report.py)
#   export   compact results for git: data/b2fix_boost/, docs/results/b2fix_<server>.json
# env: RUNS=runs/b2fix  SHARDS (s5090 8, others 6)
set -euo pipefail
SERVER=${1:?usage: scripts/run_b2fix.sh s5090|a3090|b3090|r4090 [phase ...]}
shift
PHASES=("${@:-all}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
RUNS=${RUNS:-runs/b2fix}
N_DEMOS=3; B=2; ROUNDS=10
ALF_MODEL=${ALF_MODEL:-qwen3-8b}
ALF_DEMOS=data/alfworld_room_demos.json  # groups = room types, D = pool[:3], held-out = pool[3:13]
ROOMS=(kitchen living_room bedroom bathroom)

case "$SERVER" in
  s5090) PORTS=(8004 8006); SERVE=alf2; SHARDS=${SHARDS:-8}; CFG=fix12 ;;
  r4090) PORTS=(8004 8006); SERVE=alf2; SHARDS=${SHARDS:-6}; CFG=fix12_s1 ;;
  b3090) PORTS=(8004 8006 8012 8014); SERVE=alf4; SHARDS=${SHARDS:-6}; CFG=fix1 ;;
  a3090) PORTS=(8004 8006 8012 8014); SERVE=alf4; SHARDS=${SHARDS:-6}; CFG=fix12nc ;;
  *) echo "unknown server: $SERVER (s5090 | a3090 | b3090 | r4090)" >&2; exit 1 ;;
esac
QUEUE=("eval:ens@0" "eval:ens@1" "heldout" "eval:fewshot")   # the longest first
case $CFG in
  fix1)     FLAGS=(--score_unit step --alpha_sum_cap 1 --no_repick) ;;
  fix12)    FLAGS=(--score_unit step --alpha_sum_cap 1 --no_repick --candidates 3 --adopt edge) ;;
  fix12_s1) FLAGS=(--score_unit step --alpha_sum_cap 1 --no_repick --candidates 3 --adopt edge --seed 1) ;;
  fix12nc)  FLAGS=(--score_unit step --no_repick --candidates 3 --adopt edge) ;;
esac

LOGS=${LOGS:-logs/b2fix/$SERVER}
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }
ENV=(env "BOOST_MODEL=$ALF_MODEL")
served_model() { curl -sf -m 5 "localhost:$1/v1/models" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true; }
complete() {  # complete <group file>: 0 when it is a finished boosting2 run in ReAct form
  "$PY" -c "import json,sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r.get('status') == 'complete' and r.get('policy') == 'think' else 1)" "$1" 2>/dev/null
}

ALF=$RUNS/alf
BOOST=$ALF/boost/$CFG
boosted() { local g; for g in "${ROOMS[@]}"; do complete "$BOOST/$g.json" || return 1; done; }
boosting() {  # the rooms spread over the vLLM servers
  local g n=0 pids=() names=() fail=0 i
  for g in "${ROOMS[@]}"; do
    n=$((n + 1))
    complete "$BOOST/$g.json" && continue
    "${ENV[@]}" "$PY" ver1/boost2.py --env alfworld --demos "$ALF_DEMOS" --n_demos "$N_DEMOS" --B "$B" --rounds "$ROUNDS" \
      --groups "$g" --policy think --port "${PORTS[$(( (n - 1) % ${#PORTS[@]} ))]}" --out "$BOOST" "${FLAGS[@]}" \
      > "$LOGS/boost_${CFG}_$g.log" 2>&1 &
    pids+=($!); names+=("$g")
  done
  (( ${#pids[@]} )) && say "start boosting $CFG: ${names[*]}"
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then say "done  boost $CFG ${names[$i]}"; else say "FAILED boost $CFG ${names[$i]} (see $LOGS/boost_${CFG}_${names[$i]}.log)"; fail=1; fi
  done
  return $fail
}
job_done() {  # job_done <job>
  local kind arm half=
  IFS=: read -r kind arm <<< "$1"
  if [[ $kind == heldout ]]; then [[ -f $ALF/heldout/$CFG/stage1.json ]]; return; fi
  [[ $arm == *@* ]] && { half=_${arm#*@}; arm=${arm%@*}; }
  [[ -f $ALF/eval/$CFG/$arm/.complete$half ]]
}
job() {  # job <job> <port>
  local kind arm half= s n pids=() fail=0 out
  IFS=: read -r kind arm <<< "$1"
  if [[ $kind == heldout ]]; then
    "${ENV[@]}" "$PY" ver1/stage1.py --env alfworld --boost "$BOOST" --demos "$ALF_DEMOS" --val_from "$N_DEMOS" --n_val 10 \
      --policy think --port "$2" --out "$ALF/heldout/$CFG" > "$LOGS/heldout_$CFG.log" 2>&1
    return
  fi
  [[ $arm == *@* ]] && { half=${arm#*@}; arm=${arm%@*}; }
  for s in $(seq 0 $((SHARDS - 1))); do
    if [[ -n $half ]]; then n="$((2 * s + half))/$((2 * SHARDS))"; else n="$s/$SHARDS"; fi
    "${ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$BOOST" --demos "$ALF_DEMOS" --arm "$arm" \
      --eval_demos all --policy think --port "$2" --shard "$n" --out "$ALF/eval/$CFG" \
      > "$LOGS/eval_${CFG}_${arm}${half:+_h$half}_$s.log" 2>&1 &
    pids+=($!)
  done
  for s in "${pids[@]}"; do wait "$s" || fail=1; done
  [[ $fail == 0 ]] || return 1
  out=$ALF/eval/$CFG/$arm
  touch "$out/.complete${half:+_$half}"
  if [[ -f $out/.complete_0 && -f $out/.complete_1 ]]; then touch "$out/.complete"; fi
}
CLAIMS=$LOGS/claims
worker() {  # worker <port index>: takes the next unclaimed job until none is left
  local port=${PORTS[$1]} j claim
  while :; do
    claim=
    for j in "${QUEUE[@]}"; do
      job_done "$j" && continue
      mkdir "$CLAIMS/${j//[:@]/.}" 2>/dev/null || continue   # atomic: one worker gets it
      claim=$j; break
    done
    [[ -n $claim ]] || return 0
    say "start $claim $CFG :$port"
    if job "$claim" "$port"; then say "done  $claim $CFG"; else say "FAILED $claim $CFG (see $LOGS/${claim%%:*}_*.log)"; fi
  done
}
phase_run() {  # one invocation per server at a time: the claims of an earlier invocation are dropped
  local i pids=() j fail=0
  boosting || { say "a boosting FAILED: the held-out report and the arms are not run"; return 1; }
  rm -rf "$CLAIMS"; mkdir -p "$CLAIMS"
  for i in "${!PORTS[@]}"; do worker "$i" & pids+=($!); sleep 2; done
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  for j in "${QUEUE[@]}"; do job_done "$j" || { say "NOT DONE $j $CFG"; fail=1; }; done
  return $fail
}

phase_serve() {
  local p t up=1
  for p in "${PORTS[@]}"; do [[ $(served_model "$p") == "$ALF_MODEL" ]] || up=0; done
  if [[ $up == 1 ]]; then say "vLLM already up on ${PORTS[*]}"; return 0; fi
  for p in "${PORTS[@]}"; do
    [[ -z $(served_model "$p") ]] || { say "port $p serves '$(served_model "$p")': stop that server first (by PID), then serve again"; return 1; }
  done
  TOPK=${TOPK:-20} scripts/serve_vllm.sh "$SERVE"
  for p in "${PORTS[@]}"; do
    for t in $(seq 1 180); do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null && break; sleep 10; done
    [[ -n $(served_model "$p") ]] || { say "vLLM :$p did not come up (see vllm_*.log)"; return 1; }
    say "vLLM :$p up ($(served_model "$p"))"
  done
}

phase_check() {
  local bad=0 p m f
  for p in "${PORTS[@]}"; do
    m=$(served_model "$p")
    [[ $m == "$ALF_MODEL" ]] && say "ok   vLLM :$p $m" || { say "MISSING/WRONG vLLM :$p (serves '${m:-nothing}', need $ALF_MODEL; phase serve)"; bad=1; }
  done
  for f in vllm_alf*.log; do
    [[ -f $f ]] || continue
    if grep -q "dtype=torch.float16" "$f"; then say "BROKEN $f: float16 server; restart with scripts/serve_vllm.sh (bfloat16)"; bad=1
    elif grep -q "dtype=torch.bfloat16" "$f"; then say "ok   $f bfloat16"; fi
  done
  if sha256sum -c --quiet - > "$LOGS/check_sha.log" 2>&1 <<'SHAEOF'
1a4036b60d92b56247834bac9852b4d5dff2ea9cfd5c250ec74bffd953215bba  data/alfworld_room_demos.json
70053da7a50fee87449ca1f25b5d8c461f567bbee6c00fae1e34761201d3a0a5  data/alfworld_valid_unseen_134.json
SHAEOF
  then say "ok   data files (sha256)"
  else say "CHANGED or MISSING data files (see $LOGS/check_sha.log; git pull, do not regenerate)"; bad=1; fi
  [[ -d ${ALFWORLD_DATA:-/workspace/alfworld_data} ]] && say "ok   ALFWORLD_DATA" || { say "MISSING ${ALFWORLD_DATA:-/workspace/alfworld_data}"; bad=1; }
  if "${ENV[@]}" "$PY" - > "$LOGS/check_alfworld.log" 2>&1 <<'PYEOF'
import json, sys
sys.path.insert(0, '.')
from boost.envs import load
E = load('alfworld')
plan = json.load(open('data/alfworld_valid_unseen_134.json'))
rec = plan['splits']['valid_unseen_all'][0]
env = E.AlfFactory(split='eval_out_of_distribution').make(rec['gamefile'], step_limit=plan['max_steps'])
obs, adm = env.reset()
assert adm, 'no admissible commands'
env.close()
print('ok', rec['gamefile'], len(adm))
PYEOF
  then say "ok   ALFWorld game loads"
  else say "BROKEN ALFWorld (venv, ALFWORLD_DATA or game files; see $LOGS/check_alfworld.log)"; bad=1; fi
  for f in tests/test_core.py tests/test_think.py tests/test_boost2.py; do
    CUDA_VISIBLE_DEVICES= "$PY" "$f" > "$LOGS/check_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED (see $LOGS)"; bad=1; }
  done
  bash -n scripts/run_b2fix.sh || bad=1
  [[ $bad == 0 ]] && say "check passed ($CFG: ${FLAGS[*]})" || { say "check FAILED"; return 1; }
}

phase_status() {
  "$PY" - "$RUNS" "$CFG" <<'PYEOF'
import glob, json, os, sys
runs, c = sys.argv[1], sys.argv[2]
order = {t['index']: k for k, t in enumerate(json.load(open('data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen_all'])}
def cell(f, g):
    if not os.path.exists(f):
        return f'{g}:-'
    r = json.load(open(f))
    return f"{g}:{r['status']}({len(r['feedbacks'])} feedbacks, sum {sum(x['alpha'] for x in r['feedbacks']):.2f}, round {len(r['rounds'])})"
print(f'boost   {c:9s} ' + ' '.join(cell(f'{runs}/alf/boost/{c}/{g}.json', g) for g in ['kitchen', 'living_room', 'bedroom', 'bathroom']))
print(f"heldout {c:9s} {'done' if os.path.exists(f'{runs}/alf/heldout/{c}/stage1.json') else '-'}")
for arm in ('ens', 'fewshot'):
    d = f'{runs}/alf/eval/{c}/{arm}'
    fs = [json.load(open(f)) for f in glob.glob(f'{d}/task_*.json')]
    print(f"eval    {c:9s} {arm:8s} {len(fs):3d}/134 success {sum(t['success'] for t in fs):3d}" + ('  complete' if os.path.exists(f'{d}/.complete') else ''))
PYEOF
}
phase_summary() { "$PY" analysis/b2_report.py "$RUNS"; }
phase_export() { "$PY" analysis/b2_export.py "$SERVER" "$RUNS" b2fix; }

phase_all() {
  phase_check || return 1
  if phase_run; then say "COMPLETE $SERVER $CFG"; else say "NOT COMPLETE $SERVER $CFG (see the FAILED / NOT DONE lines above; the same command resumes)"; return 1; fi
}

for ph in "${PHASES[@]}"; do
  declare -F "phase_$ph" > /dev/null || { echo "unknown phase: $ph" >&2; exit 1; }
  say "=== $SERVER phase $ph (git $(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo ', uncommitted changes'))"
  "phase_$ph"
done
