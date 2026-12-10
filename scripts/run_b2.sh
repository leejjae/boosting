#!/usr/bin/env bash
# boosting2 (spec_boosting2.md, ver1/boost2.py) on four servers: ALFWorld (Qwen3-8B) and WebArena-Lite (Qwen3-32B-AWQ),
# ReAct form (--policy think), N = 3 demonstrations (D = pool[:3]), B = 2 steps per round, K = 10 rounds, one attempt
# per task. GUIDE_b2.md is the runbook.
#
# Configs (one boosting run of the groups):
#   main      the spec's defaults; per round it also logs, for the same B_k, a feedback in the formats `rule` and `obs`
#             (--probes, the format ablation of 6.4)
#   nofs      no demonstrations in any prompt (6.4 / 6.6)            ver1/boost2.py --no_fewshot, evaluate --eval_demos none
#   nowrong   the writer does not see the model's wrong action (6.4)  --no_wrong_action
#   stepunit  scoring on every step outside B_k (6.4)                 --score_unit step
#   B1        one step per round (6.4)                                --B 1
# Arms of 6.2 / 6.3 (ver1/evaluate.py): fewshot = (i), context = (a), ens1 = (b), ens = (c).
#
# Every server boosts its own groups and runs every arm of them, so nothing moves between servers and the arms of a
# group share a server.
#   server  vLLM (scripts/serve_vllm.sh)                 work
#   s5090   STAGE=alf (default): alf2, 8B :8004 :8006   ALFWorld nofs: boosting, held-out, fewshot (no D) and ens
#           STAGE=web: wa2, 32B :8000 :8002, sets a b c  WebArena shopping, reddit: boosting, held-out, 4 arms;
#                                                        held-out report of the published ver1 boosting (6.2 (d))
#   a3090   wa_pairs, 32B tp2 :8000 :8002, sets a b      WebArena shopping_admin, gitlab: boosting, held-out, 4 arms
#   b3090   alf4, 8B :8004 :8006 :8012 :8014             ALFWorld main: boosting, held-out, 4 arms (ens and ens1 in halves)
#   r4090   alf2, 8B :8004 :8006                         ALFWorld nowrong, stepunit, B1: boosting and held-out
#
# ALFWorld: first the boostings of this server (the rooms spread over the vLLM servers), then one worker per vLLM server
# takes the next unclaimed job of ALF_QUEUE:
#   heldout:<config>             ver1/stage1.py on the 10 demonstrations per room that are not in D
#   eval:<config>:<arm>[@h]      SHARDS processes on that server; @0 / @1 = the tasks with an even / odd position
# WebArena: per site, boosting, then a free container set takes the site's next unclaimed arm (ens, ens1, context,
# fewshot) and restores the site before it; one job = one arm on all tasks of one site, in order on one set. The
# held-out report runs beside the arms once this server's sites are boosted.
# Finished work is skipped (group files with status 'complete', task files, .complete markers), so the same command
# resumes a stopped run.
#
# usage: scripts/run_b2.sh <s5090|a3090|b3090|r4090> [phase ...]     (default phase: all)
#   smoke_offline  unit tests, script syntax, the whole path on a fake LLM (no GPU)
#   serve          start this server's vLLM if it is not up
#   check          models, bfloat16, KV cache, data hashes, venvs, an ALFWorld game / site URLs and the restore
#                  connection, disk (changes nothing)
#   smoke          live: stage 0 of one group and one task (runs/b2_smoke; WebArena: after a restore on the last set)
#   all            check, then this server's work
#   status         progress of this server's jobs
#   summary        boosting, held-out and success tables (analysis/b2_report.py)
#   export         compact results for git: data/b2_boost/, docs/results/b2_<server>.json
# env: STAGE=alf|web (s5090)  RUNS=runs/b2  SHARDS (s5090 8, others 6)  SKIP_RESTORE=0  MIN_FREE_GB=100
set -euo pipefail
SERVER=${1:?usage: scripts/run_b2.sh s5090|a3090|b3090|r4090 [phase ...]}
shift
PHASES=("${@:-all}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYW=${PYW:-/workspace/venvs/webarena/bin/python}
export JITRL_RELEASE=${JITRL_RELEASE:-$ROOT/third_party/jitrl}
export WA_HOST_ADDR=${WA_HOST_ADDR:-172.17.0.1}
RUNS=${RUNS:-runs/b2}
STAGE=${STAGE:-alf}
N_DEMOS=3; B=2; ROUNDS=10
SKIP_RESTORE=${SKIP_RESTORE:-0}
MIN_FREE_GB=${MIN_FREE_GB:-100}
ALF_MODEL=${ALF_MODEL:-qwen3-8b}
WA_MODEL=${WA_MODEL:-qwen3-32b}
ALF_DEMOS=data/alfworld_room_demos.json  # GUIDE_DEMOS.md: groups = room types, D = pool[:3], held-out = pool[3:13]
WEB_DEMOS=data/webarena_demos.json
VER1_WEB=data/v1r_boost/web_K3           # the published ver1 boosting (6.2 (d))
RESTORE=$JITRL_RELEASE/experiments/webarena_sd/site_restore.py
MIN_KV=32768
ROOMS=(kitchen living_room bedroom bathroom)
WEB_ARMS=(ens ens1 context fewshot)      # queue order within a site: the longest first

ALF_PORTS=(); WA_PORTS=(); ALF_CONFIGS=(); ALF_QUEUE=(); WEB_SITES=(); SETS=(); HELD_VER1=0
case "$SERVER" in
  s5090)
    if [[ $STAGE == alf ]]; then
      ALF_PORTS=(8004 8006); SERVE=alf2; SHARDS=${SHARDS:-8}; ALF_CONFIGS=(nofs)
      ALF_QUEUE=(heldout:nofs eval:nofs:ens eval:nofs:fewshot)
    elif [[ $STAGE == web ]]; then
      WA_PORTS=(8000 8002); SERVE=wa2; SETS=(a b c); WEB_SITES=(shopping reddit); HELD_VER1=1
    else echo "s5090: STAGE=alf | web" >&2; exit 1; fi ;;
  a3090) WA_PORTS=(8000 8002); SERVE=wa_pairs; SETS=(a b); WEB_SITES=(shopping_admin gitlab) ;;
  b3090) ALF_PORTS=(8004 8006 8012 8014); SERVE=alf4; SHARDS=${SHARDS:-6}; ALF_CONFIGS=(main)
         ALF_QUEUE=(heldout:main eval:main:ens@0 eval:main:ens@1 eval:main:ens1@0 eval:main:ens1@1 eval:main:context eval:main:fewshot) ;;
  r4090) ALF_PORTS=(8004 8006); SERVE=alf2; SHARDS=${SHARDS:-6}; ALF_CONFIGS=(nowrong stepunit B1)
         ALF_QUEUE=(heldout:nowrong heldout:stepunit heldout:B1) ;;
  *) echo "unknown server: $SERVER (s5090 | a3090 | b3090 | r4090)" >&2; exit 1 ;;
esac
SHARDS=${SHARDS:-6}
uses_alf() { (( ${#ALF_CONFIGS[@]} )); }
uses_web() { (( ${#WEB_SITES[@]} )); }

LOGS=${LOGS:-logs/b2/$SERVER}
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }
ALF_ENV=(env "BOOST_MODEL=$ALF_MODEL")
WA_ENV=(env "BOOST_MODEL=$WA_MODEL")
served_model() { curl -sf -m 5 "localhost:$1/v1/models" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true; }
wa_port() { echo "${WA_PORTS[$(( $1 % ${#WA_PORTS[@]} ))]}"; }
complete() {  # complete <group file>: 0 when it is a finished boosting2 run in ReAct form
  "$PY" -c "import json,sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r.get('status') == 'complete' and r.get('policy') == 'think' else 1)" "$1" 2>/dev/null
}
boost_flags() {  # boost_flags <config>
  case $1 in
    main) echo "--probes rule,obs" ;;
    nofs) echo "--no_fewshot" ;;
    nowrong) echo "--no_wrong_action" ;;
    stepunit) echo "--score_unit step" ;;
    B1) echo "--B 1" ;;
    *) echo "unknown config $1" >&2; return 1 ;;
  esac
}
eval_demos() { [[ $1 == nofs ]] && echo none || echo all; }

# ---- ALFWorld (Qwen3-8B) ----------------------------------------------------------------------------------------------
ALF=$RUNS/alf
alf_boosted() {  # alf_boosted <config>: every room's group file is complete
  local g
  for g in "${ROOMS[@]}"; do complete "$ALF/boost/$1/$g.json" || return 1; done
}
alf_boosting() {  # every config of this server at once, the rooms spread over the vLLM servers
  local c g n=0 pids=() names=() fail=0 flags i
  for c in "${ALF_CONFIGS[@]}"; do
    read -r -a flags <<< "$(boost_flags "$c")"
    for g in "${ROOMS[@]}"; do
      n=$((n + 1))
      complete "$ALF/boost/$c/$g.json" && continue
      "${ALF_ENV[@]}" "$PY" ver1/boost2.py --env alfworld --demos "$ALF_DEMOS" --n_demos "$N_DEMOS" --B "$B" --rounds "$ROUNDS" \
        --groups "$g" --policy think --port "${ALF_PORTS[$(( (n - 1) % ${#ALF_PORTS[@]} ))]}" --out "$ALF/boost/$c" "${flags[@]}" \
        > "$LOGS/boost_${c}_$g.log" 2>&1 &
      pids+=($!); names+=("$c $g")
    done
  done
  (( ${#pids[@]} )) && say "start boosting: ${names[*]}"
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then say "done  boost ${names[$i]}"; else say "FAILED boost ${names[$i]} (see $LOGS/boost_${names[$i]// /_}.log)"; fail=1; fi
  done
  return $fail
}
alf_job_dir() { echo "$ALF/eval/$1/$2"; }   # alf_job_dir <config> <arm>
alf_job_done() {  # alf_job_done <job>
  local kind cfg arm half
  IFS=: read -r kind cfg arm <<< "$1"
  if [[ $kind == heldout ]]; then [[ -f $ALF/heldout/$cfg/stage1.json ]]; return; fi
  half=; [[ $arm == *@* ]] && { half=_${arm#*@}; arm=${arm%@*}; }
  [[ -f $(alf_job_dir "$cfg" "$arm")/.complete$half ]]
}
alf_job() {  # alf_job <job> <port>
  local kind cfg arm half= s n pids=() fail=0 out
  IFS=: read -r kind cfg arm <<< "$1"
  if [[ $kind == heldout ]]; then
    "${ALF_ENV[@]}" "$PY" ver1/stage1.py --env alfworld --boost "$ALF/boost/$cfg" --demos "$ALF_DEMOS" --val_from "$N_DEMOS" --n_val 10 \
      --policy think --port "$2" --out "$ALF/heldout/$cfg" > "$LOGS/heldout_$cfg.log" 2>&1
    return
  fi
  [[ $arm == *@* ]] && { half=${arm#*@}; arm=${arm%@*}; }
  out=$ALF/eval/$cfg
  for s in $(seq 0 $((SHARDS - 1))); do
    if [[ -n $half ]]; then n="$((2 * s + half))/$((2 * SHARDS))"; else n="$s/$SHARDS"; fi
    "${ALF_ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$ALF/boost/$cfg" --demos "$ALF_DEMOS" --arm "$arm" \
      --eval_demos "$(eval_demos "$cfg")" --policy think --port "$2" --shard "$n" --out "$out" \
      > "$LOGS/eval_${cfg}_${arm}${half:+_h$half}_$s.log" 2>&1 &
    pids+=($!)
  done
  for s in "${pids[@]}"; do wait "$s" || fail=1; done
  [[ $fail == 0 ]] || return 1
  out=$(alf_job_dir "$cfg" "$arm")
  touch "$out/.complete${half:+_$half}"
  if [[ -f $out/.complete_0 && -f $out/.complete_1 ]]; then touch "$out/.complete"; fi
}
ALF_CLAIMS=$LOGS/alf_claims
alf_worker() {  # alf_worker <port index>: takes the next unclaimed job until none is left
  local port=${ALF_PORTS[$1]} j claim
  while :; do
    claim=
    for j in "${ALF_QUEUE[@]}"; do
      alf_job_done "$j" && continue
      mkdir "$ALF_CLAIMS/${j//[:@]/.}" 2>/dev/null || continue   # atomic: one worker gets it
      claim=$j; break
    done
    [[ -n $claim ]] || return 0
    say "start $claim :$port"
    if alf_job "$claim" "$port"; then say "done  $claim"; else say "FAILED $claim (see $LOGS/${claim%%:*}_*.log)"; fi
  done
}
phase_alf() {  # one invocation per server at a time: the claims of an earlier invocation are dropped
  uses_alf || return 0
  local i pids=() j fail=0 c
  alf_boosting || say "a boosting FAILED: its jobs are not run"
  rm -rf "$ALF_CLAIMS"; mkdir -p "$ALF_CLAIMS"
  for j in "${ALF_QUEUE[@]}"; do  # a job of a config whose boosting is not complete is never claimed
    IFS=: read -r _ c _ <<< "$j"
    alf_boosted "$c" || mkdir -p "$ALF_CLAIMS/${j//[:@]/.}"
  done
  for i in "${!ALF_PORTS[@]}"; do alf_worker "$i" & pids+=($!); sleep 2; done
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  for c in "${ALF_CONFIGS[@]}"; do alf_boosted "$c" || { say "NOT DONE boost $c"; fail=1; }; done
  for j in "${ALF_QUEUE[@]}"; do alf_job_done "$j" || { say "NOT DONE $j"; fail=1; }; done
  return $fail
}

# ---- WebArena (Qwen3-32B-AWQ) ----------------------------------------------------------------------------------------
WEB=$RUNS/web
WEB_WORK=$WEB/boost_work/main   # boosting work folder (cache, log)
WEB_PUB=$WEB/boost/main         # a site's group file is copied here when it is complete: the arms read this folder
site_url() {
  local base off
  case $1 in shopping) base=7770 ;; shopping_admin) base=7780 ;; gitlab) base=8023 ;; reddit) base=9999 ;; esac
  case $2 in a) off=0 ;; b) off=10000 ;; c) off=20000 ;; esac
  echo "http://$WA_HOST_ADDR:$((base + off))/"
}
web_boost_one() {  # web_boost_one <site> <port>
  local flags
  read -r -a flags <<< "$(boost_flags main)"
  "${WA_ENV[@]}" "$PYW" ver1/boost2.py --env webarena --demos "$WEB_DEMOS" --n_demos "$N_DEMOS" --B "$B" --rounds "$ROUNDS" \
    --groups "$1" --policy think --port "$2" --out "$WEB_WORK" "${flags[@]}" > "$LOGS/boost_main_$1.log" 2>&1 || return 1
  mkdir -p "$WEB_PUB"
  cp "$WEB_WORK/$1.json" "$WEB_PUB/.$1.json.tmp" && mv "$WEB_PUB/.$1.json.tmp" "$WEB_PUB/$1.json"
}
web_boosting() {  # then the held-out reports (they need every site of this server; the arms do not wait for them)
  local i pids=() fail=0 site
  rm -f "$LOGS/web_boost.failed"
  for i in "${!WEB_SITES[@]}"; do
    site=${WEB_SITES[$i]}
    complete "$WEB_PUB/$site.json" && { say "boosting of $site is done already"; continue; }
    say "start boost main $site :$(wa_port "$i")"
    ( web_boost_one "$site" "$(wa_port "$i")" && say "done  boost main $site" || { say "FAILED boost main $site (see $LOGS/boost_main_$site.log)"; exit 1; } ) &
    pids+=($!)
  done
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  [[ $fail == 0 ]] || { touch "$LOGS/web_boost.failed"; return 1; }
  web_heldout main "$WEB_PUB" || fail=1
  if [[ $HELD_VER1 == 1 ]]; then web_heldout ver1 "$VER1_WEB" || fail=1; fi
  return $fail
}
web_heldout() {  # web_heldout <name> <boost dir>
  [[ -f $WEB/heldout/$1/stage1.json ]] && return 0
  say "start heldout web $1"
  if "${WA_ENV[@]}" "$PYW" ver1/stage1.py --env webarena --boost "$2" --demos "$WEB_DEMOS" --val_from "$N_DEMOS" --n_val 10 \
       --policy think --port "$(wa_port 1)" --out "$WEB/heldout/$1" > "$LOGS/heldout_web_$1.log" 2>&1; then say "done  heldout web $1"
  else say "FAILED heldout web $1 (a report only; see $LOGS/heldout_web_$1.log)"; return 1; fi
}
web_job_dir() { echo "$WEB/eval/main/$1/$2"; }   # web_job_dir <arm> <site>
WEB_CLAIMS=$LOGS/web_claims
web_set_worker() {  # web_set_worker <site index> <set index>: this set takes the site's next unclaimed arm
  local site=${WEB_SITES[$1]} set=${SETS[$2]} p arm claim waiting
  p=$(wa_port $(($1 + $2)))
  while :; do
    waiting=0; claim=
    for arm in "${WEB_ARMS[@]}"; do
      [[ -f $(web_job_dir "$arm" "$site")/.complete ]] && continue
      [[ -d $WEB_CLAIMS/$site/$arm ]] && continue
      if ! complete "$WEB_PUB/$site.json"; then waiting=1; continue; fi   # every arm reads the site's group file
      mkdir "$WEB_CLAIMS/$site/$arm" 2>/dev/null || continue             # another set took it
      claim=$arm; break
    done
    if [[ -z $claim ]]; then
      (( waiting )) || return 0
      [[ -f $LOGS/web_boost.failed ]] && { say "web $site set $set: boosting failed, its arms are not run"; return 1; }
      sleep "${POLL_SECONDS:-60}"; continue
    fi
    if [[ $SKIP_RESTORE != 1 ]]; then
      say "restore $site set $set before $claim"
      "$PYW" "$RESTORE" "$site" --set "$set" --execute > "$LOGS/restore_${site}_${set}.log" 2>&1 \
        || { say "FAILED restore $site set $set (see $LOGS/restore_${site}_${set}.log)"; return 1; }
    fi
    say "start web $claim $site set $set :$p"
    if "${WA_ENV[@]}" "$PYW" ver1/evaluate.py --env webarena --boost "$WEB_PUB" --demos "$WEB_DEMOS" --arm "$claim" --policy think \
         --site "$site" --site_set "$set" --port "$p" --out "$WEB/eval/main" >> "$LOGS/web_${claim}_${site}.log" 2>&1; then
      mkdir -p "$(web_job_dir "$claim" "$site")"; touch "$(web_job_dir "$claim" "$site")/.complete"
      say "done  web $claim $site"
    else say "FAILED web $claim $site (see $LOGS/web_${claim}_${site}.log)"; return 1; fi
  done
}
phase_web() {  # one invocation per server at a time: the claims of an earlier invocation are dropped
  uses_web || return 0
  local s i pids=() fail=0 b arm
  rm -rf "${WEB_CLAIMS:?}"
  ( web_boosting ) & b=$!
  for s in "${!WEB_SITES[@]}"; do
    mkdir -p "$WEB_CLAIMS/${WEB_SITES[$s]}"
    for i in "${!SETS[@]}"; do ( web_set_worker "$s" "$i" ) & pids+=($!); done
  done
  wait $b || { say "WebArena boosting or held-out FAILED"; fail=1; }
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  for s in "${WEB_SITES[@]}"; do for arm in "${WEB_ARMS[@]}"; do
    [[ -f $(web_job_dir "$arm" "$s")/.complete ]] || { say "NOT DONE web $arm $s"; fail=1; }
  done; done
  return $fail
}

# ---- serve, check, smoke ---------------------------------------------------------------------------------------------
phase_serve() {
  local p t up=1 want
  for p in "${ALF_PORTS[@]}" "${WA_PORTS[@]}"; do
    want=$ALF_MODEL; [[ " ${WA_PORTS[*]:-} " == *" $p "* ]] && want=$WA_MODEL
    [[ $(served_model "$p") == "$want" ]] || up=0
  done
  if [[ $up == 1 ]]; then say "vLLM already up on ${ALF_PORTS[*]:-} ${WA_PORTS[*]:-}"; return 0; fi
  for p in "${ALF_PORTS[@]}" "${WA_PORTS[@]}"; do
    [[ -z $(served_model "$p") ]] || { say "port $p serves '$(served_model "$p")': stop the servers of this stage first (by PID), then serve again"; return 1; }
  done
  TOPK=${TOPK:-20} scripts/serve_vllm.sh "$SERVE"
  for p in "${ALF_PORTS[@]}" "${WA_PORTS[@]}"; do
    for t in $(seq 1 180); do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null && break; sleep 10; done
    [[ -n $(served_model "$p") ]] || { say "vLLM :$p did not come up (see vllm_*.log)"; return 1; }
    say "vLLM :$p up ($(served_model "$p"))"
  done
}

phase_check() {
  local bad=0 p m f kv set site code free pat
  for p in "${ALF_PORTS[@]}"; do
    m=$(served_model "$p")
    [[ $m == "$ALF_MODEL" ]] && say "ok   vLLM :$p $m" || { say "MISSING/WRONG vLLM :$p (serves '${m:-nothing}', need $ALF_MODEL; phase serve)"; bad=1; }
  done
  for p in "${WA_PORTS[@]}"; do
    m=$(served_model "$p")
    [[ $m == "$WA_MODEL" ]] && say "ok   vLLM :$p $m" || { say "MISSING/WRONG vLLM :$p (serves '${m:-nothing}', need $WA_MODEL; phase serve)"; bad=1; }
  done
  uses_alf && pat='vllm_alf*.log' || pat='vllm_wa*.log'
  for f in $pat; do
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
bf78465e811dc2777726a04eb5470210f539a2245a74f3fe38af3f8752fd41e6  data/webarena_demos.json
8e5aedb43c2dd83b6f2e8739cc3574e2d2308c008a16c49c7eb292d929128583  data/webarena_lite_129.json
8a6e3f4ac9f14fb1f57fa96abebb0f109239cc225d35f00b9f4e2d9f6ace18ea  data/v1r_boost/web_K3/gitlab.json
c7c82da56cc482f885ef8fb8ca99424827b16f1ae947dcdf850818eb47193ef4  data/v1r_boost/web_K3/reddit.json
3388d737c8d717f120266cb5ade1a17abd2c6e66851f9847b83b35acde256e5a  data/v1r_boost/web_K3/shopping.json
5be4152051543aef70e6b4ccdb737e0e889a90fbe1d1808ebb693872fe4e4838  data/v1r_boost/web_K3/shopping_admin.json
SHAEOF
  then say "ok   data files (sha256)"
  else say "CHANGED or MISSING data files (see $LOGS/check_sha.log; git pull, do not regenerate)"; bad=1; fi
  if uses_alf; then
    [[ -d ${ALFWORLD_DATA:-/workspace/alfworld_data} ]] && say "ok   ALFWORLD_DATA" || { say "MISSING ${ALFWORLD_DATA:-/workspace/alfworld_data}"; bad=1; }
    if "${ALF_ENV[@]}" "$PY" - > "$LOGS/check_alfworld.log" 2>&1 <<'PYEOF'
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
  fi
  if uses_web; then
    for f in "$RESTORE" "$JITRL_RELEASE/experiments/webarena_sd/host/host_restore_connection.json"; do
      [[ -e $f ]] && say "ok   $f" || { say "MISSING $f"; bad=1; }
    done
    "$PYW" -c 'import browsergym.core, numpy' 2>/dev/null && say "ok   $PYW (browsergym)" || { say "BROKEN $PYW (import browsergym)"; bad=1; }
    for set in "${SETS[@]}"; do for site in "${WEB_SITES[@]}"; do
      code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$(site_url "$site" "$set")" || true)
      if [[ $code == 200 || $code == 302 ]]; then say "ok   $site set $set ($code)"; else say "DOWN $site set $set ($(site_url "$site" "$set") -> $code)"; bad=1; fi
    done; done
    if [[ $SKIP_RESTORE != 1 ]]; then
      if "$PYW" "$RESTORE" "${WEB_SITES[0]}" --set "${SETS[0]}" > "$LOGS/check_restore.log" 2>&1; then say "ok   restore connection (plan only)"
      else say "BROKEN restore connection (see $LOGS/check_restore.log)"; bad=1; fi
    fi
    free=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
    (( free >= MIN_FREE_GB )) && say "ok   disk: $free GB free on /" \
      || { say "LOW disk: $free GB free on / (< $MIN_FREE_GB GB; every restore keeps a 5-12 GB backup container on the Docker host)"; bad=1; }
  fi
  [[ $bad == 0 ]] && say "check passed" || { say "check FAILED"; return 1; }
}

phase_smoke_offline() {  # no GPU (CUDA hidden), no vLLM, no site
  local f out=runs/b2_smoke_offline
  for f in tests/test_core.py tests/test_think.py tests/test_boost2.py; do
    CUDA_VISIBLE_DEVICES= "$PY" "$f" > "$LOGS/smoke_offline_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED (see $LOGS)"; return 1; }
  done
  bash -n scripts/run_b2.sh && bash -n scripts/serve_vllm.sh && say "unit tests and script syntax ok"
  rm -rf "$out"
  if uses_alf; then
    CUDA_VISIBLE_DEVICES= "$PY" tests/smoke_b2_offline.py alfworld "$out/alf" > "$LOGS/smoke_offline_alf.log" 2>&1 \
      || { say "offline ALFWorld path FAILED (see $LOGS/smoke_offline_alf.log)"; return 1; }
    grep -E "^alfworld " "$LOGS/smoke_offline_alf.log" || true
  fi
  if uses_web; then
    CUDA_VISIBLE_DEVICES= "$PYW" tests/smoke_b2_offline.py webarena "$out/web" > "$LOGS/smoke_offline_web.log" 2>&1 \
      || { say "offline WebArena path FAILED (see $LOGS/smoke_offline_web.log)"; return 1; }
    grep -E "^webarena " "$LOGS/smoke_offline_web.log" || true
  fi
  say "smoke_offline done (fake LLM; outputs in $out)"
}

phase_smoke() {  # live: stage 0 of one group (--rounds 0), then one fewshot task on it; outputs in runs/b2_smoke
  local out=runs/b2_smoke flags site last
  if uses_alf; then
    read -r -a flags <<< "$(boost_flags "${ALF_CONFIGS[0]}")"
    "${ALF_ENV[@]}" "$PY" ver1/boost2.py --env alfworld --demos "$ALF_DEMOS" --n_demos "$N_DEMOS" --B "$B" --rounds 0 --groups living_room \
      --policy think --port "${ALF_PORTS[0]}" --out "$out/alf/boost" "${flags[@]}" > "$LOGS/smoke_boost.log" 2>&1 \
      || { say "smoke boost FAILED (see $LOGS/smoke_boost.log)"; return 1; }
    "${ALF_ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$out/alf/boost" --demos "$ALF_DEMOS" --arm fewshot \
      --eval_demos "$(eval_demos "${ALF_CONFIGS[0]}")" --policy think --port "${ALF_PORTS[${#ALF_PORTS[@]}-1]}" --limit 1 --out "$out/alf/eval" \
      > "$LOGS/smoke_eval.log" 2>&1 || { say "smoke eval FAILED (see $LOGS/smoke_eval.log)"; return 1; }
  fi
  if uses_web; then
    site=${WEB_SITES[0]}; last=${SETS[${#SETS[@]}-1]}
    "${WA_ENV[@]}" "$PYW" ver1/boost2.py --env webarena --demos "$WEB_DEMOS" --n_demos "$N_DEMOS" --B "$B" --rounds 0 --groups "$site" \
      --policy think --port "${WA_PORTS[0]}" --out "$out/web/boost" > "$LOGS/smoke_boost.log" 2>&1 \
      || { say "smoke boost FAILED (see $LOGS/smoke_boost.log)"; return 1; }
    [[ $SKIP_RESTORE == 1 ]] || "$PYW" "$RESTORE" "$site" --set "$last" --execute > "$LOGS/smoke_restore.log" 2>&1 \
      || { say "smoke restore FAILED (see $LOGS/smoke_restore.log)"; return 1; }
    "${WA_ENV[@]}" "$PYW" ver1/evaluate.py --env webarena --boost "$out/web/boost" --demos "$WEB_DEMOS" --arm fewshot --policy think \
      --site "$site" --site_set "$last" --port "${WA_PORTS[${#WA_PORTS[@]}-1]}" --limit 1 --out "$out/web/eval" \
      > "$LOGS/smoke_eval.log" 2>&1 || { say "smoke eval FAILED (see $LOGS/smoke_eval.log)"; return 1; }
  fi
  "$PY" - "$out" <<'PYEOF'
import glob, json, sys
for f in sorted(glob.glob(f'{sys.argv[1]}/*/boost/*.json')):
    r = json.load(open(f))
    print(f"stage 0 {r['env']} {r['group']}: {r['stage0']['n_steps']} steps, mean step loss {r['stage0']['mean_step_loss']:.2f}, "
          f"expert first choice {r['stage0']['top1_rate']:.2f}")
for f in sorted(glob.glob(f'{sys.argv[1]}/**/task_*.json', recursive=True)):
    d = json.load(open(f))
    print(f"{d['arm']} {d['env']}: task {d.get('index', d.get('task_id'))} success={d['success']} steps={len(d['steps'])} "
          f"{d['elapsed_seconds'] / max(1, len(d['steps'])):.1f} s/step")
PYEOF
  say "smoke ok (outputs in $out)"
}

# ---- status, summary, export -----------------------------------------------------------------------------------------
phase_status() {
  "$PY" - "$RUNS" "${ALF_CONFIGS[*]:-}" "${ALF_QUEUE[*]:-}" "${WEB_SITES[*]:-}" "${WEB_ARMS[*]}" "$HELD_VER1" <<'PYEOF'
import collections, glob, json, os, sys
runs, configs, queue, sites, arms, ver1 = sys.argv[1], sys.argv[2].split(), sys.argv[3].split(), sys.argv[4].split(), sys.argv[5].split(), sys.argv[6]
rooms = ['kitchen', 'living_room', 'bedroom', 'bathroom']
lite = collections.Counter(r['site'] for r in json.load(open('data/webarena_lite_129.json'))['splits']['lite'])
def cell(f, g):
    if not os.path.exists(f):
        return f'{g}:-'
    r = json.load(open(f))
    return f"{g}:{r['status']}({len(r['feedbacks'])} feedbacks, round {len(r['rounds'])})"
for c in configs:
    print(f'alf boost   {c:9s} ' + ' '.join(cell(f'{runs}/alf/boost/{c}/{g}.json', g) for g in rooms))
for j in queue:
    kind, c, *arm = j.split(':')
    if kind == 'heldout':
        print(f"alf heldout {c:9s} {'done' if os.path.exists(f'{runs}/alf/heldout/{c}/stage1.json') else '-'}")
    else:
        arm, _, half = arm[0].partition('@')
        d = f'{runs}/alf/eval/{c}/{arm}'
        fs = [json.load(open(f)) for f in glob.glob(f'{d}/task_*.json')]
        if half:
            order = {t['index']: k for k, t in enumerate(json.load(open('data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen_all'])}
            fs = [t for t in fs if order[t['index']] % 2 == int(half)]
        n = 67 if half else 134
        done = os.path.exists(f'{d}/.complete' + (f'_{half}' if half else ''))
        print(f"alf eval    {c:9s} {arm + ('@' + half if half else ''):9s} {len(fs):3d}/{n} success {sum(t['success'] for t in fs):3d}" + ('  complete' if done else ''))
for s in sites:
    print('web boost   main      ' + cell(f'{runs}/web/boost_work/main/{s}.json', s))
if sites:
    for h in ['main'] + (['ver1'] if ver1 == '1' else []):
        print(f"web heldout {h:9s} {'done' if os.path.exists(f'{runs}/web/heldout/{h}/stage1.json') else '-'}")
for s in sites:
    for a in arms:
        d = f'{runs}/web/eval/main/{a}/{s}'
        fs = [json.load(open(f)) for f in glob.glob(f'{d}/task_*.json')]
        print(f"web eval    {s:15s} {a:8s} {len(fs):3d}/{lite[s]} success {sum(t['success'] for t in fs):3d}" + ('  complete' if os.path.exists(f'{d}/.complete') else ''))
PYEOF
}
phase_summary() { "$PY" analysis/b2_report.py "$RUNS"; }
phase_export() { "$PY" analysis/b2_export.py "$SERVER" "$RUNS"; }

phase_all() {
  local tag=; [[ $SERVER == s5090 ]] && tag=" (stage $STAGE)"
  phase_check || return 1
  local fail=0
  phase_alf || fail=1
  phase_web || fail=1
  [[ $fail == 0 ]] && say "COMPLETE $SERVER$tag" || { say "NOT COMPLETE $SERVER$tag (see the FAILED / NOT DONE lines above; the same command resumes)"; return 1; }
}

for ph in "${PHASES[@]}"; do
  declare -F "phase_$ph" > /dev/null || { echo "unknown phase: $ph" >&2; exit 1; }
  say "=== $SERVER phase $ph (git $(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo ', uncommitted changes'))"
  "phase_$ph"
done
