#!/usr/bin/env bash
# Rollouts on the expert-demonstration instructions (ver1/rollouts.py, GUIDE_rollouts.md): 8 attempts per instruction,
# ReAct actor without demonstrations, T = 0.7.
#   WebArena  71 demo tasks (non-Lite) x 8, Qwen3-32B-AWQ   every server, its share (ver1/rollouts.py assign)
#   ALFWorld  52 demo games (train) x 8, Qwen3-8B            b3090 and r4090 first (their 8B servers are up after b2)
#
#   server  vLLM                                    work
#   s5090   wa2: 32B :8000 :8002, sets a b c        WebArena
#   a3090   wa_pairs: 32B :8000 :8002, sets a b     WebArena
#   b3090   alf4: 8B :8004 :8006 :8012 :8014,       ALFWorld, then (8B stopped) WebArena
#           then wa_pairs: 32B :8000 :8002, sets a b
#   r4090   alf2: 8B :8004 :8006,                   ALFWorld, then (8B stopped) WebArena
#           then wa_tp: 32B :8000, sets a b
#
# usage: scripts/run_rollouts.sh <s5090|a3090|b3090|r4090> [phase ...]
#   precheck     no GPU, changes nothing: code, data hashes, venvs, site URLs, restore connection, disk, ALFWorld game
#   check_alf    8B on this server's ALFWorld ports            serve_alf   start them if not up
#   smoke_alf    one ALFWorld attempt (attempt 1 of the first instruction of this server; it counts as a result)
#   alf          this server's ALFWorld attempts (SLOTS_ALF worker processes per 8B port)
#   stop8b       stop this repo's 8B vLLM servers on the ALFWorld ports (by PID), wait until the GPUs are free
#   serve        start the 32B servers if they are not up       check   32B, bfloat16, KV cache
#   smoke        one WebArena attempt (attempt 1 of the first read task of this server, after a restore on the last set;
#                SMOKE_SITE=gitlab picks the first read task of that site)
#   web          this server's WebArena attempts
#   after_b2     wait until run_b2.sh of this server has ended, then everything above in order (the night run)
#   status | export | report
# env: SLOTS (attempts in flight per 32B port; default KV // 6000, 4..12)  SLOTS_ALF=6  MIN_FREE_GB=50  SKIP_RESTORE=0
#      OWNERS="a3090 r4090" (take other servers' unfinished instructions; after a git pull, never while they still run)
set -euo pipefail
SERVER=${1:?usage: scripts/run_rollouts.sh s5090|a3090|b3090|r4090 [phase ...]}
shift
PHASES=("${@:-after_b2}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYW=${PYW:-/workspace/venvs/webarena/bin/python}
export JITRL_RELEASE=${JITRL_RELEASE:-$ROOT/third_party/jitrl}
export WA_HOST_ADDR=${WA_HOST_ADDR:-172.17.0.1}
export ALFWORLD_DATA=${ALFWORLD_DATA:-/workspace/alfworld_data}
RESTORE=$JITRL_RELEASE/experiments/webarena_sd/site_restore.py
MIN_FREE_GB=${MIN_FREE_GB:-50}
SLOTS_ALF=${SLOTS_ALF:-6}
MIN_KV=32768
SITES=(shopping shopping_admin gitlab reddit)
ALF_PORTS=(); SERVE_ALF=
case "$SERVER" in
  s5090) SETS=(a b c); WA_PORTS=(8000 8002); SERVE_WA=wa2; WA_LOGS=(vllm_wa0.log vllm_wa1.log) ;;
  a3090) SETS=(a b); WA_PORTS=(8000 8002); SERVE_WA=wa_pairs; WA_LOGS=(vllm_wa0.log vllm_wa1.log) ;;
  b3090) SETS=(a b); WA_PORTS=(8000 8002); SERVE_WA=wa_pairs; WA_LOGS=(vllm_wa0.log vllm_wa1.log)
         ALF_PORTS=(8004 8006 8012 8014); SERVE_ALF=alf4 ;;
  r4090) SETS=(a b); WA_PORTS=(8000); SERVE_WA=wa_tp; WA_LOGS=(vllm_wa0.log)
         ALF_PORTS=(8004 8006); SERVE_ALF=alf2 ;;
  *) echo "unknown server: $SERVER (s5090 | a3090 | b3090 | r4090)" >&2; exit 1 ;;
esac
uses_alf() { (( ${#ALF_PORTS[@]} )); }
read -r -a OWN <<< "${OWNERS:-$SERVER}"
RFLAG=(); [[ ${SKIP_RESTORE:-0} == 1 ]] && RFLAG=(--skip_restore)

LOGS=${LOGS:-logs/rollouts/$SERVER}
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }
served_model() { curl -sf -m 5 "localhost:$1/v1/models" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true; }
site_url() {
  local base off
  case $1 in shopping) base=7770 ;; shopping_admin) base=7780 ;; gitlab) base=8023 ;; reddit) base=9999 ;; esac
  case $2 in a) off=0 ;; b) off=10000 ;; c) off=20000 ;; esac
  echo "http://$WA_HOST_ADDR:$((base + off))/"
}
missing() {  # missing <webarena|alfworld>: attempts of this server's instructions without a result
  "$PY" - "$1" "${OWN[@]}" <<'PYEOF'
import sys
sys.path.insert(0, 'ver1')
import rollouts as R
print(sum(len(R.pending(it)) for it in R.owned(sys.argv[1], sys.argv[2:])))
PYEOF
}

# ---- precheck (no GPU) -----------------------------------------------------------------------------------------------
phase_precheck() {
  local bad=0 set site code free p
  say "git $(git log --oneline -1 | cut -c1-80)$(git diff --quiet || echo ' (uncommitted changes)')"
  if sha256sum -c --quiet - > "$LOGS/precheck_sha.log" 2>&1 <<'SHAEOF'
1a4036b60d92b56247834bac9852b4d5dff2ea9cfd5c250ec74bffd953215bba  data/alfworld_room_demos.json
bf78465e811dc2777726a04eb5470210f539a2245a74f3fe38af3f8752fd41e6  data/webarena_demos.json
SHAEOF
  then say "ok   data files (sha256)"; else say "CHANGED or MISSING data files (see $LOGS/precheck_sha.log)"; bad=1; fi
  "$PY" ver1/rollouts.py assign | sed 's/^/     /' | tee -a "$LOGS/progress.txt"
  [[ -x $PYW ]] && "$PYW" -c 'import browsergym.core' 2>/dev/null && say "ok   $PYW (browsergym)" || { say "BROKEN $PYW"; bad=1; }
  for set in "${SETS[@]}"; do for site in "${SITES[@]}"; do
    code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$(site_url "$site" "$set")" || true)
    if [[ $code == 200 || $code == 302 ]]; then say "ok   $site set $set ($code)"; else say "DOWN $site set $set ($(site_url "$site" "$set") -> $code)"; bad=1; fi
  done; done
  if [[ ${SKIP_RESTORE:-0} != 1 ]]; then
    for p in "$RESTORE" "$JITRL_RELEASE/experiments/webarena_sd/host/host_restore_connection.json"; do
      [[ -e $p ]] && say "ok   $p" || { say "MISSING $p"; bad=1; }
    done
    if "$PYW" "$RESTORE" shopping --set "${SETS[0]}" > "$LOGS/precheck_restore.log" 2>&1; then say "ok   restore connection (plan only)"
    else say "BROKEN restore connection (see $LOGS/precheck_restore.log)"; bad=1; fi
  fi
  free=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
  (( free >= MIN_FREE_GB )) && say "ok   disk: $free GB free on /" || { say "LOW disk: $free GB free on / (< $MIN_FREE_GB GB)"; bad=1; }
  if uses_alf; then
    [[ -d $ALFWORLD_DATA ]] && say "ok   ALFWORLD_DATA" || { say "MISSING $ALFWORLD_DATA"; bad=1; }
    if CUDA_VISIBLE_DEVICES= "$PY" - "$SERVER" > "$LOGS/precheck_alfworld.log" 2>&1 <<'PYEOF'
import sys
sys.path.insert(0, '.'); sys.path.insert(0, 'ver1')
import rollouts as R
from boost.envs import alfworld as A
it = R.owned('alfworld', [sys.argv[1]])[0]
fac = A.AlfFactory(split='train')
env = fac.make(it['gamefile'], step_limit=30)
obs, adm = env.reset()
assert adm
env.close()
print('ok', it['id'], A.goal_of(obs))
PYEOF
    then say "ok   ALFWorld train game loads"; else say "BROKEN ALFWorld (see $LOGS/precheck_alfworld.log)"; bad=1; fi
  fi
  for p in "${ALF_PORTS[@]}" "${WA_PORTS[@]}"; do say "info :$p serves '$(served_model "$p")'"; done
  [[ $bad == 0 ]] && say "precheck passed" || { say "precheck FAILED"; return 1; }
}

# ---- vLLM ------------------------------------------------------------------------------------------------------------
wait_up() {  # wait_up <port> <model>
  local t
  for t in $(seq 1 180); do [[ $(served_model "$1") == "$2" ]] && return 0; sleep 10; done
  return 1
}
phase_check_alf() {
  local p bad=0
  for p in "${ALF_PORTS[@]}"; do
    [[ $(served_model "$p") == qwen3-8b ]] && say "ok   vLLM :$p qwen3-8b" || { say "MISSING vLLM :$p (serves '$(served_model "$p")', need qwen3-8b)"; bad=1; }
  done
  return $bad
}
phase_serve_alf() {
  phase_check_alf > /dev/null 2>&1 && { say "8B already up on ${ALF_PORTS[*]}"; return 0; }
  local p
  for p in "${ALF_PORTS[@]}"; do
    [[ -z $(served_model "$p") || $(served_model "$p") == qwen3-8b ]] || { say "port $p serves '$(served_model "$p")': not starting 8B"; return 1; }
  done
  TOPK=20 scripts/serve_vllm.sh "$SERVE_ALF"
  for p in "${ALF_PORTS[@]}"; do wait_up "$p" qwen3-8b || { say "8B :$p did not come up"; return 1; }; say "vLLM :$p up (qwen3-8b)"; done
}
phase_stop8b() {
  local p pids=() pid t used
  for p in "${ALF_PORTS[@]}"; do
    for pid in $(pgrep -f "vllm_serve_prompt_cache\.py .*--served-model-name qwen3-8b .*--port $p( |$)" || true); do
      [[ $pid == "$$" ]] || pids+=("$pid")
    done
  done
  if (( ${#pids[@]} )); then
    say "stopping 8B vLLM: PIDs ${pids[*]} (ports ${ALF_PORTS[*]})"
    kill -TERM "${pids[@]}" 2>/dev/null || true
    for t in $(seq 1 36); do
      for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && break; pid=; done
      [[ -z ${pid:-} ]] && break
      sleep 5
    done
    for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && { say "PID $pid still alive after 3 min: SIGKILL"; kill -KILL "$pid" 2>/dev/null || true; }; done
  else say "no 8B vLLM of this repo on ${ALF_PORTS[*]}"; fi
  for t in $(seq 1 60); do  # the 32B needs ~88 % of every GPU it uses
    used=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$1 > 0.11 * $2 {n++} END {print n + 0}')
    [[ $used == 0 ]] && { say "GPUs free"; return 0; }
    sleep 10
  done
  say "GPUs still in use after stopping the 8B servers; not starting the 32B:"
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv | tee -a "$LOGS/progress.txt"
  nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv | tee -a "$LOGS/progress.txt" || true
  return 1
}
phase_serve() {
  local p up=1
  for p in "${WA_PORTS[@]}"; do [[ $(served_model "$p") == qwen3-32b ]] || up=0; done
  [[ $up == 1 ]] && { say "32B already up on ${WA_PORTS[*]}"; return 0; }
  for p in "${WA_PORTS[@]}"; do
    [[ -z $(served_model "$p") || $(served_model "$p") == qwen3-32b ]] || { say "port $p serves '$(served_model "$p")': stop it first"; return 1; }
  done
  say "starting 32B: scripts/serve_vllm.sh $SERVE_WA"
  TOPK=20 scripts/serve_vllm.sh "$SERVE_WA"
  for p in "${WA_PORTS[@]}"; do wait_up "$p" qwen3-32b || { say "32B :$p did not come up (see ${WA_LOGS[*]})"; return 1; }; say "vLLM :$p up (qwen3-32b)"; done
}
web_slots() {
  local kv
  if [[ -n ${SLOTS:-} ]]; then echo "$SLOTS"; return; fi
  kv=$(cat "${WA_LOGS[@]}" 2>/dev/null | grep -o "GPU KV cache size: [0-9,]* tokens" | tr -dc '0-9\n' | sort -n | head -1)
  [[ -n $kv ]] || { echo 6; return; }
  kv=$((kv / 6000)); (( kv < 4 )) && kv=4; (( kv > 12 )) && kv=12
  echo "$kv"
}
phase_check() {
  local p f kv bad=0
  for p in "${WA_PORTS[@]}"; do
    [[ $(served_model "$p") == qwen3-32b ]] && say "ok   vLLM :$p qwen3-32b" || { say "MISSING vLLM :$p (serves '$(served_model "$p")')"; bad=1; }
  done
  for f in "${WA_LOGS[@]}"; do
    [[ -f $f ]] || { say "no $f"; continue; }
    grep -q "dtype=torch.bfloat16" "$f" && say "ok   $f bfloat16" || { say "BROKEN $f: not bfloat16"; bad=1; }
    kv=$(grep -o "GPU KV cache size: [0-9,]* tokens" "$f" | tail -1 | tr -dc '0-9')
    [[ -n $kv ]] && { (( kv >= MIN_KV )) && say "ok   $f KV cache $kv tokens" || { say "SMALL $f KV cache $kv"; bad=1; }; }
  done
  say "attempts in flight per 32B port: $(web_slots)"
  [[ $bad == 0 ]] && say "check passed" || { say "check FAILED"; return 1; }
}

# ---- rollouts --------------------------------------------------------------------------------------------------------
phase_smoke_alf() {
  local id
  id=$("$PY" -c "import sys; sys.path.insert(0, 'ver1'); import rollouts as R; print(R.owned('alfworld', ['$SERVER'])[0]['id'])")
  rm -rf "$LOGS/alf_claims_smoke"
  BOOST_MODEL=qwen3-8b "$PY" ver1/rollouts.py alf_worker --server "$SERVER" --port "${ALF_PORTS[0]}" --claims "$LOGS/alf_claims_smoke" \
    --only "$id" --k_only 1 --concurrency 1 > "$LOGS/smoke_alf.log" 2>&1 || { say "smoke_alf FAILED (see $LOGS/smoke_alf.log)"; return 1; }
  grep -E "r1 success" "$LOGS/smoke_alf.log" | tail -1 | sed 's/^/     /' | tee -a "$LOGS/progress.txt"
  [[ -f runs/rollouts/alfworld/$(echo "$id" | cut -d: -f1)/demo_$(printf %02d "$(echo "$id" | cut -d: -f2)")_r1.json ]] \
    || { say "smoke_alf wrote no result (see $LOGS/smoke_alf.log)"; return 1; }
  say "smoke_alf ok ($id r1)"
}
phase_alf() {
  local p i pass pids=() n
  for pass in 1 2; do  # pass 2 retries attempts that failed twice in pass 1
    n=$(missing alfworld)
    (( n == 0 )) && break
    rm -rf "$LOGS/alf_claims"; mkdir -p "$LOGS/alf_claims"
    say "start ALFWorld pass $pass: $n attempts, $SLOTS_ALF workers on each of ${ALF_PORTS[*]}"
    pids=()
    for p in "${ALF_PORTS[@]}"; do
      for i in $(seq 1 "$SLOTS_ALF"); do
        BOOST_MODEL=qwen3-8b "$PY" ver1/rollouts.py alf_worker --server "$SERVER" --port "$p" --claims "$LOGS/alf_claims" \
          --concurrency "$SLOTS_ALF" --owners "${OWN[@]}" >> "$LOGS/alf_${p}_$i.log" 2>&1 &
        pids+=($!)
        sleep 1
      done
    done
    for i in "${pids[@]}"; do wait "$i" || say "an ALFWorld worker exited with an error (see $LOGS/alf_*.log)"; done
  done
  n=$(missing alfworld)
  (( n == 0 )) && say "done  ALFWorld rollouts" || { say "NOT DONE ALFWorld: $n attempts missing (see $LOGS/alf_*.log)"; return 1; }
}
phase_smoke() {
  local id last=${SETS[${#SETS[@]}-1]} port=${WA_PORTS[${#WA_PORTS[@]}-1]}
  id=$("$PY" -c "import sys; sys.path.insert(0, 'ver1'); import rollouts as R; print(next(it['id'] for it in R.owned('webarena', ['$SERVER']) if not it['state'] and it['group'] == ('${SMOKE_SITE:-}' or it['group'])))")
  say "smoke: $id attempt 1 on set $last :$port"
  BOOST_MODEL=qwen3-32b "$PYW" ver1/rollouts.py run --server "$SERVER" --sets "$last" --ports "$port" --slots 1 --only "$id" --k_only 1 \
    --logs "$LOGS" "${RFLAG[@]}" > "$LOGS/smoke_web.log" 2>&1 \
    || { say "smoke FAILED (see $LOGS/smoke_web.log and $LOGS/web/)"; return 1; }
  say "smoke ok ($id r1)"
}
phase_web() {
  local slots
  slots=$(web_slots)
  say "start WebArena rollouts: sets ${SETS[*]}, ports ${WA_PORTS[*]}, $slots attempts per port, owners ${OWN[*]}"
  if BOOST_MODEL=qwen3-32b "$PYW" ver1/rollouts.py run --server "$SERVER" --sets "${SETS[@]}" --ports "${WA_PORTS[@]}" --slots "$slots" \
       --owners "${OWN[@]}" --logs "$LOGS" "${RFLAG[@]}" > "$LOGS/web_run.log" 2>&1; then
    say "done  WebArena rollouts"
  else say "NOT DONE WebArena: $(missing webarena) attempts missing (see $LOGS/web_run.log; the same command resumes)"; return 1; fi
}

b2_running() {
  pgrep -f "run_b2\.sh $SERVER( |$)" > /dev/null && return 0
  pgrep -f "ver1/(evaluate|boost2|stage1)\.py .*runs/b2" > /dev/null && return 0
  return 1
}
phase_after_b2() {
  local fail=0
  if b2_running; then
    say "waiting for run_b2.sh $SERVER to end (checked every 2 min)"
    while b2_running; do sleep 120; done
  fi
  say "b2 has ended: $(grep -E 'COMPLETE' "logs/b2/$SERVER/progress.txt" 2>/dev/null | tail -1 || echo 'no COMPLETE line')"
  if uses_alf; then
    if phase_serve_alf && phase_check_alf && phase_smoke_alf; then phase_alf || fail=1; else say "ALFWorld rollouts skipped (8B or smoke failed)"; fail=1; fi
    phase_stop8b || { say "NOT COMPLETE rollouts $SERVER (GPUs not free for the 32B)"; return 1; }
  fi
  phase_serve && phase_check && phase_smoke && phase_web || fail=1
  [[ $fail == 0 ]] && say "COMPLETE rollouts $SERVER" || { say "NOT COMPLETE rollouts $SERVER (see the FAILED / NOT DONE lines; phases alf / web resume)"; return 1; }
}

phase_status() { "$PY" analysis/rollouts.py status --server "$SERVER"; }
phase_export() { "$PY" analysis/rollouts.py export --server "$SERVER" ${OWNERS:+--owners $OWNERS}; }
phase_report() { "$PY" analysis/rollouts.py report --json "docs/results/rollouts_report.json"; }

for ph in "${PHASES[@]}"; do
  declare -F "phase_$ph" > /dev/null || { echo "unknown phase: $ph" >&2; exit 1; }
  say "=== $SERVER rollouts phase $ph (git $(git rev-parse --short HEAD 2>/dev/null || echo none))"
  "phase_$ph"
done
