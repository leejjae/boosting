#!/usr/bin/env bash
# ver1 variants on ALFWorld (Qwen3-8B, ReAct form, K = 3): which factor explains that `ens` does not beat `fewshot`.
# GUIDE_v1x_alf.md is the runbook.
#
# Factors (2 x 2 x 2 x 2 = 16 cases)
#   A  few-shot in the prompt   fs | nofs   ver1/boost.py --no_fewshot, ver1/evaluate.py --eval_demos none
#   B  bounded log-probs        b0 | b1     ver1/boost.py --smooth 0.05 (evaluate.py reads it from the group files)
#   C  adoption                 c0 | c1     ver1/boost.py --adopt fix
#   D  sum of the coefficients  d0 | d1     ver1/evaluate.py --alpha_sum_cap 1 (evaluation only)
# config = <A>_<B><C>: one boosting run of the four rooms (8 configs). case = <config>_<D>: `ens` on the 134 tasks.
#   fs_b0c0 is the published data/v1r_boost/alf_K3 (not boosted again); fs_b0c0_d0 is r4090's finished
#   runs/v1r_4s/alf_K3/eval/ens (not run again).
# Base runs (`fewshot`, no notes):
#   base_fs    D in the prompt. Every server runs it: 4 repeats of one method = the run-to-run spread, and the check
#              that the servers agree.
#   base_nofs  no D in the prompt (a3090).
#
# Each server boosts its own configs and evaluates both cases of each, so d0 and d1 of a config share a server.
#   server  vLLM (8B)                      configs
#   s5090   alf2: :8004 :8006              fs_b1c0  fs_b0c1
#   a3090   alf4: :8004 :8006 :8012 :8014  fs_b1c1  nofs_b0c0  (+ base_nofs)
#   b3090   alf4                           nofs_b1c0  nofs_b0c1
#   r4090   alf2                           fs_b0c0 (d1 only)  nofs_b1c1
#
# One worker per vLLM server takes the next job of the queue that is ready (an evaluation waits for its boosting):
#   boost:<config>  the four rooms at once on that server
#   eval:<case> / base:<name>   SHARDS processes (task index % SHARDS) on that server
# Finished work is skipped (group files with status 'complete', task files, .complete markers), so the same command
# resumes a stopped run.
#
# usage: scripts/run_v1x_alf.sh <s5090|a3090|b3090|r4090> [phase ...]     (default phase: all)
#   serve          start the 8B servers if they are not up
#   check          models, bfloat16, KV cache, data hashes, the published fs_b0c0 boosting, an ALFWorld game
#   smoke_offline  unit tests + script syntax (no GPU)
#   smoke          one task of fewshot with and without D on the live server (runs/v1x_smoke)
#   all            check, then the queue
#   status         progress of this server's jobs
#   heldout        every finished boosting of this server on the 10 demonstrations of each room that are not in D
#                  (ver1/stage1.py): how often the expert action is the first choice, without and with the notes
#   extra          the queue added on 2026-12-10 for the idle servers (EXTRA below), then heldout
#   summary        success rates and boosting results of this server
#   export         write the compact results for git (data/v1x_boost/<config>/, docs/results/v1x_<server>.json)
# env: RUNS=runs/v1x  SHARDS (s5090 8, others 6)  EPS=0.05  ALF_MODEL=qwen3-8b
set -euo pipefail
SERVER=${1:?usage: scripts/run_v1x_alf.sh s5090|a3090|b3090|r4090 [phase ...]}
shift
PHASES=("${@:-all}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
RUNS=${RUNS:-runs/v1x}
K=3
EPS=${EPS:-0.05}
ALF_MODEL=${ALF_MODEL:-qwen3-8b}
DEMOS=data/alfworld_room_demos.json
PUB_FS=data/v1r_boost/alf_K3   # fs_b0c0: the published boosting of the ReAct-form run
MIN_KV=32768
ROOMS=(kitchen living_room bedroom bathroom)

case "$SERVER" in
  s5090) PORTS=(8004 8006); SERVE=alf2; SHARDS=${SHARDS:-8}
         QUEUE=(boost:fs_b1c0 boost:fs_b0c1 base:base_fs eval:fs_b1c0_d0 eval:fs_b1c0_d1 eval:fs_b0c1_d0 eval:fs_b0c1_d1) ;;
  a3090) PORTS=(8004 8006 8012 8014); SERVE=alf4; SHARDS=${SHARDS:-6}
         QUEUE=(boost:fs_b1c1 boost:nofs_b0c0 base:base_fs base:base_nofs
                eval:fs_b1c1_d0 eval:fs_b1c1_d1 eval:nofs_b0c0_d0 eval:nofs_b0c0_d1) ;;
  b3090) PORTS=(8004 8006 8012 8014); SERVE=alf4; SHARDS=${SHARDS:-6}
         QUEUE=(boost:nofs_b1c0 boost:nofs_b0c1 base:base_fs
                eval:nofs_b1c0_d0 eval:nofs_b1c0_d1 eval:nofs_b0c1_d0 eval:nofs_b0c1_d1) ;;
  r4090) PORTS=(8004 8006); SERVE=alf2; SHARDS=${SHARDS:-6}
         QUEUE=(boost:nofs_b1c1 eval:fs_b0c0_d1 base:base_fs eval:nofs_b1c1_d0 eval:nofs_b1c1_d1) ;;
  *) echo "unknown server: $SERVER (s5090 | a3090 | b3090 | r4090)" >&2; exit 1 ;;
esac
# EXTRA (phase extra): the same-server reference of s5090's configs (fs_b0c0 was evaluated on r4090 only), the base
# without D on r4090 (its nofs config had none on its own server), and repeats of base_fs (the run-to-run spread).
# HELD: the configs whose held-out report this server writes (its own boostings; s5090 also the published fs_b0c0).
EXTRA=(); HELD=()
for _j in "${QUEUE[@]}"; do [[ $_j == boost:* ]] && HELD+=("${_j#boost:}"); done
case "$SERVER" in
  s5090) EXTRA=(eval:fs_b0c0_d0 eval:fs_b0c0_d1); HELD=(fs_b0c0 "${HELD[@]}") ;;
  r4090) EXTRA=(base:base_nofs base:base_fs_r2 base:base_fs_r3) ;;
esac

LOGS=${LOGS:-logs/v1x/$SERVER}
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }
ENV=(env "BOOST_MODEL=$ALF_MODEL")
served_model() { curl -sf -m 5 "localhost:$1/v1/models" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true; }

# ---- configs and cases -----------------------------------------------------------------------------------------------
boost_dir() { [[ $1 == fs_b0c0 ]] && echo "$PUB_FS" || echo "$RUNS/boost/$1"; }   # boost_dir <config>
boost_flags() {                                                                   # boost_flags <config>
  local f=()
  [[ $1 == nofs_* ]] && f+=(--no_fewshot)
  [[ $1 == *_b1c? ]] && f+=(--smooth "$EPS")
  [[ $1 == *_b?c1 ]] && f+=(--adopt fix)
  echo "${f[*]:-}"
}
boosted() {  # boosted <config>: 0 when every room's group file is complete
  "$PY" - "$(boost_dir "$1")" "${ROOMS[@]}" <<'PYEOF' 2>/dev/null
import json, sys
d, rooms = sys.argv[1], sys.argv[2:]
sys.exit(0 if all(json.load(open(f'{d}/{g}.json')).get('status') == 'complete' for g in rooms) else 1)
PYEOF
}
job_dir() {  # job_dir <kind> <name>: where the job's task files go
  case $1 in
    eval) echo "$RUNS/eval/$2/ens" ;;
    base) echo "$RUNS/eval/$2/fewshot" ;;
  esac
}
job_done() {  # job_done <kind> <name>
  case $1 in
    boost) boosted "$2" ;;
    *) [[ -f $(job_dir "$1" "$2")/.complete ]] ;;
  esac
}
job_ready() {  # job_ready <kind> <name>: an evaluation needs its boosting
  case $1 in
    eval) boosted "${2%_d?}" ;;
    *) return 0 ;;
  esac
}

# ---- jobs ------------------------------------------------------------------------------------------------------------
run_boost() {  # run_boost <config> <port>
  local cfg=$1 port=$2 g pids=() fail=0 flags
  read -r -a flags <<< "$(boost_flags "$cfg")"
  for g in "${ROOMS[@]}"; do
    "${ENV[@]}" "$PY" ver1/boost.py --env alfworld --demos "$DEMOS" --K "$K" --groups "$g" --policy think --port "$port" \
      --out "$RUNS/boost/$cfg" "${flags[@]}" > "$LOGS/boost_${cfg}_$g.log" 2>&1 &
    pids+=($!)
  done
  for g in "${pids[@]}"; do wait "$g" || fail=1; done
  return $fail
}
run_eval() {  # run_eval <kind> <name> <port>
  local kind=$1 name=$2 port=$3 s pids=() fail=0 arm=ens cfg demos=all flags=() out
  if [[ $kind == base ]]; then
    arm=fewshot
    [[ $name == base_nofs ]] && cfg=nofs_base || cfg=fs_b0c0
  else
    cfg=${name%_d?}
    [[ $name == *_d1 ]] && flags+=(--alpha_sum_cap 1)
  fi
  [[ $name == *nofs* ]] && demos=none
  # base_nofs reads no boosting result, but evaluate.py takes its groups and D from one: a stage-0-only run (--T 0)
  if [[ $cfg == nofs_base ]]; then
    "${ENV[@]}" "$PY" ver1/boost.py --env alfworld --demos "$DEMOS" --K "$K" --policy think --port "$port" --no_fewshot --T 0 \
      --out "$RUNS/boost/nofs_base" > "$LOGS/boost_nofs_base.log" 2>&1 || return 1
  fi
  out=$RUNS/eval/$name
  for s in $(seq 0 $((SHARDS - 1))); do
    "${ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$(boost_dir "$cfg")" --demos "$DEMOS" --arm "$arm" --eval_demos "$demos" \
      --policy think --port "$port" --shard "$s/$SHARDS" --out "$out" "${flags[@]}" > "$LOGS/${kind}_${name}_$s.log" 2>&1 &
    pids+=($!)
  done
  for s in "${pids[@]}"; do wait "$s" || fail=1; done
  [[ $fail == 0 ]] && touch "$(job_dir "$kind" "$name")/.complete"
  return $fail
}

CLAIMS=$LOGS/claims
worker() {  # worker <port index>: takes the next ready, unclaimed job until none is left
  local port=${PORTS[$1]} j kind name pending claim
  while :; do
    pending=0; claim=
    for j in "${QUEUE[@]}"; do
      kind=${j%%:*}; name=${j#*:}
      job_done "$kind" "$name" && continue
      [[ -e $CLAIMS/$kind.$name ]] && { [[ -e $CLAIMS/$kind.$name.failed ]] || pending=1; continue; }
      if ! job_ready "$kind" "$name"; then   # waits for its boosting, unless that boosting failed
        [[ -e $CLAIMS/boost.${name%_d?}.failed ]] || pending=1
        continue
      fi
      mkdir "$CLAIMS/$kind.$name" 2>/dev/null || continue   # atomic: one worker gets it
      claim=$j; break
    done
    if [[ -z $claim ]]; then
      (( pending )) || return 0
      sleep 30; continue
    fi
    kind=${claim%%:*}; name=${claim#*:}
    say "start $kind $name :$port"
    if { [[ $kind == boost ]] && run_boost "$name" "$port"; } || { [[ $kind != boost ]] && run_eval "$kind" "$name" "$port"; }; then
      say "done  $kind $name"
    else
      say "FAILED $kind $name (see $LOGS/${kind}_${name}_*.log)"; touch "$CLAIMS/$kind.$name.failed"
    fi
  done
}

phase_queue() {  # one invocation per server at a time: the claims of an earlier invocation are dropped
  local i pids=() j fail=0
  rm -rf "$CLAIMS"; mkdir -p "$CLAIMS"
  for i in "${!PORTS[@]}"; do worker "$i" & pids+=($!); sleep 2; done
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  for j in "${QUEUE[@]}"; do job_done "${j%%:*}" "${j#*:}" || { say "NOT DONE $j"; fail=1; }; done
  return $fail
}

# ---- serve, check, smoke ---------------------------------------------------------------------------------------------
phase_serve() {
  local p t up=1
  for p in "${PORTS[@]}"; do [[ $(served_model "$p") == "$ALF_MODEL" ]] || up=0; done
  if [[ $up == 1 ]]; then say "vLLM already up on ${PORTS[*]}"; return 0; fi
  for p in "${PORTS[@]}"; do
    [[ -z $(served_model "$p") ]] || { say "port $p serves '$(served_model "$p")': stop that server first (by PID), then serve again"; return 1; }
  done
  TOPK=${TOPK:-20} scripts/serve_vllm.sh "$SERVE"
  for p in "${PORTS[@]}"; do
    for t in $(seq 1 120); do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null && break; sleep 10; done
    [[ $(served_model "$p") == "$ALF_MODEL" ]] || { say "vLLM :$p did not come up (see vllm_alf*.log)"; return 1; }
    say "vLLM :$p up ($(served_model "$p"))"
  done
}

phase_check() {
  local bad=0 p m f kv g
  for p in "${PORTS[@]}"; do
    m=$(served_model "$p")
    [[ $m == "$ALF_MODEL" ]] && say "ok   vLLM :$p $m" || { say "MISSING/WRONG vLLM :$p (serves '${m:-nothing}', need $ALF_MODEL; phase serve)"; bad=1; }
  done
  for f in vllm_alf*.log; do
    [[ -f $f ]] || continue
    if grep -q "dtype=torch.float16" "$f"; then say "BROKEN $f: float16 server; restart with scripts/serve_vllm.sh (bfloat16)"; bad=1
    elif grep -q "dtype=torch.bfloat16" "$f"; then say "ok   $f bfloat16"; fi
    kv=$(grep -o "GPU KV cache size: [0-9,]* tokens" "$f" | tail -1 | tr -dc '0-9')
    if [[ -n $kv ]]; then
      (( kv >= MIN_KV )) && say "ok   $f KV cache $kv tokens" || { say "SMALL $f KV cache $kv < $MIN_KV tokens"; bad=1; }
    fi
  done
  if sha256sum -c --quiet - > "$LOGS/check_sha.log" 2>&1 <<'SHAEOF'
1a4036b60d92b56247834bac9852b4d5dff2ea9cfd5c250ec74bffd953215bba  data/alfworld_room_demos.json
70053da7a50fee87449ca1f25b5d8c461f567bbee6c00fae1e34761201d3a0a5  data/alfworld_valid_unseen_134.json
4a96f9599fb8a35daa63df14a30c2343c9dfd9fabf1b22f6b201c3bd14b416a4  data/v1r_boost/alf_K3/bathroom.json
1ec462821388c09c043789ccbc99a4d5ff2539c1a7ad0a09a6ac59c3c3cf4fff  data/v1r_boost/alf_K3/bedroom.json
dd3f03ed96f9f3a4b1411de357d77e14703e23e419e3b68ff3e43c71cbaa0391  data/v1r_boost/alf_K3/kitchen.json
9d3f42d3159168c59dbfd1770b353307d606859ac32623ca785ee8f97167acab  data/v1r_boost/alf_K3/living_room.json
SHAEOF
  then say "ok   data files and the published fs_b0c0 boosting (sha256)"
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
  [[ $bad == 0 ]] && say "check passed" || { say "check FAILED"; return 1; }
}

phase_smoke_offline() {
  local f
  for f in tests/test_core.py tests/test_think.py; do
    CUDA_VISIBLE_DEVICES= "$PY" "$f" > "$LOGS/smoke_offline_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED"; return 1; }
  done
  bash -n scripts/run_v1x_alf.sh && bash -n scripts/serve_vllm.sh && say "unit tests and script syntax ok"
}

phase_smoke() {  # live: stage 0 of one room without D, then one fewshot task with D and one without
  local out=runs/v1x_smoke
  "${ENV[@]}" "$PY" ver1/boost.py --env alfworld --demos "$DEMOS" --K "$K" --groups living_room --policy think --port "${PORTS[0]}" \
    --no_fewshot --smooth "$EPS" --T 0 --out "$out/boost" > "$LOGS/smoke_boost.log" 2>&1 || { say "smoke boost FAILED (see $LOGS/smoke_boost.log)"; return 1; }
  "${ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$out/boost" --demos "$DEMOS" --arm fewshot --eval_demos none --policy think \
    --port "${PORTS[0]}" --limit 1 --out "$out/eval_nofs" > "$LOGS/smoke_eval_nofs.log" 2>&1 || { say "smoke eval (no D) FAILED (see $LOGS/smoke_eval_nofs.log)"; return 1; }
  "${ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$PUB_FS" --demos "$DEMOS" --arm ens --alpha_sum_cap 1 --policy think \
    --port "${PORTS[${#PORTS[@]}-1]}" --limit 1 --out "$out/eval_fs" > "$LOGS/smoke_eval_fs.log" 2>&1 || { say "smoke eval (ens, capped) FAILED (see $LOGS/smoke_eval_fs.log)"; return 1; }
  say "smoke ok (outputs in $out)"
}

# ---- status, summary -------------------------------------------------------------------------------------------------
phase_status() {
  "$PY" - "$RUNS" "$PUB_FS" "${QUEUE[@]}" "${EXTRA[@]}" <<'PYEOF'
import glob, json, os, sys
runs, pub, queue = sys.argv[1], sys.argv[2], sys.argv[3:]
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
for j in queue:
    kind, name = j.split(':')
    if kind == 'boost':
        cells = []
        for g in rooms:
            f = f'{runs}/boost/{name}/{g}.json'
            if os.path.exists(f):
                r = json.load(open(f))
                cells.append(f"{g}:{r['status']}({len(r['feedbacks'])} notes, round {len(r['rounds'])})")
            else:
                cells.append(f'{g}:-')
        print(f'boost {name:12s} ' + ' '.join(cells))
    else:
        d = f"{runs}/eval/{name}/{'ens' if kind == 'eval' else 'fewshot'}"
        fs = glob.glob(f'{d}/task_*.json')
        won = sum(json.load(open(f))['success'] for f in fs)
        print(f"{kind:5s} {name:12s} {len(fs):3d}/134 success {won:3d}" + ('  complete' if os.path.exists(f'{d}/.complete') else ''))
PYEOF
}

phase_summary() {
  "$PY" analysis/v1x_report.py "$RUNS" "$PUB_FS"
}

phase_heldout() {  # one config after another; a config whose report exists is skipped
  local cfg out
  for cfg in "${HELD[@]}"; do
    out=$RUNS/heldout/$cfg
    [[ -f $out/stage1.json ]] && { say "heldout $cfg: done already"; continue; }
    boosted "$cfg" || { say "heldout $cfg: its boosting is not complete; skipped"; continue; }
    say "start heldout $cfg :${PORTS[0]}"
    if "${ENV[@]}" "$PY" ver1/stage1.py --env alfworld --boost "$(boost_dir "$cfg")" --demos "$DEMOS" --val_from "$K" --n_val 10 \
         --policy think --port "${PORTS[0]}" --out "$out" > "$LOGS/heldout_$cfg.log" 2>&1; then say "done  heldout $cfg"
    else say "FAILED heldout $cfg (see $LOGS/heldout_$cfg.log)"; return 1; fi
  done
}

phase_extra() {  # one invocation of `all` or `extra` per server at a time (the claims are shared)
  (( ${#EXTRA[@]} )) || { say "no extra jobs on $SERVER"; phase_heldout; return; }
  phase_check || return 1
  QUEUE=("${EXTRA[@]}")
  if phase_queue; then say "COMPLETE $SERVER extra"; else say "extra queue FAILED"; return 1; fi
  phase_heldout
}

phase_export() {  # the compact, git-sized results of this server: data/v1x_boost/<config>/, docs/results/v1x_<server>.json
  "$PY" analysis/v1x_export.py "$SERVER" "$RUNS"
}

phase_all() {
  phase_check || return 1
  if phase_queue; then say "COMPLETE $SERVER"; else say "queue FAILED"; return 1; fi
}

for ph in "${PHASES[@]}"; do
  declare -F "phase_$ph" > /dev/null || { echo "unknown phase: $ph" >&2; exit 1; }
  say "=== $SERVER phase $ph (git $(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo ', uncommitted changes'))"
  "phase_$ph"
done
