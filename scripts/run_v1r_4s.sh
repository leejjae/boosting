#!/usr/bin/env bash
# ver1 and JitRL in ReAct form (--policy think, boost/think.py) on four servers. Same data, D (K = 3), seeds, models and
# step budget as scripts/run_v1_4s.sh; the results go to runs/v1r_4s, so the score-form run (runs/v1_4s) is untouched.
# ReAct, AWM, ACE and ReasoningBank act through the ReAct actor already: they are not run again. See GUIDE_v1r_4s.md.
#
#   scripts/run_v1r_4s.sh <server> [phase ...]          (run under tmux/nohup; every step resumes where it stopped)
#
# Layout (2026-12-09; measured costs in GUIDE_v1r_4s.md 1). E = ens, E1 = ens1, C = context, F = fewshot, J = JitRL.
#   server  GPUs / vLLM (scripts/serve_vllm.sh)        sets   WebArena-Lite (Qwen3-32B-AWQ)              ALFWorld (Qwen3-8B)
#   s5090   2 x 5090; STAGE=alf: alf2 (8B), then       a b c  boosting of all 4 sites                    boosting of all 4 rooms
#           STAGE=web (default): wa2 (32B)                    reddit, shopping: J E E1 C F               C F, J of all 4 rooms
#                                                             shopping_admin, gitlab: J E
#   a3090   4 x 3090, wa_pairs: 32B tp2 :8000, :8002   a b    shopping_admin: E1; gitlab: C F            -
#   b3090   4 x 3090, wa_pairs                         a b    gitlab: E1; shopping_admin: C F            -
#   r4090   2 x 4090, alf2: 8B :8004, :8006            -      -                                          E, E1
# - The end time is set by the longest single job (a job cannot be split: its tasks run in order on one set). The two E
#   jobs of shopping_admin and gitlab (about 7 h each beside other jobs) run on s5090, the fastest server, one per vLLM
#   server; on a 3090 server E1 has one vLLM server to itself and C and F share the other (JOB_PORT).
# - Boosting (and stage 1) runs once, on s5090, and its result is published in data/v1r_boost/{alf,web}_K3/<group>.json
#   (tracked by git). Every arm on every server reads that folder, so the arms of a group can run on several servers
#   at once and no server but s5090 runs boosting.
# - WebArena: per site, a free container set takes the site's next unclaimed job of this server (WEB_JOBS order) and
#   restores the site before it. JitRL starts at once; an arm becomes ready when its site's boosting is published.
#   One job = one arm (or JitRL) on all tasks of one site: its tasks run in order on one container set.
#
#   phase   check      endpoints (served model, bf16, KV cache), data, boosting results, venvs, site URLs, restore
#                      connection (changes nothing)
#           serve      start this server's vLLM, wait until it answers
#           alf_boost  (s5090, STAGE=alf) ALFWorld boosting, publish
#           alf_stage1, web_stage1  (s5090) the stage-1 report (spec_ver1 6.2) on the validation demonstrations. Not part
#                      of `all` unless STAGE1=1: in ReAct form every validation step costs one thought per note, more
#                      than the whole evaluation (ALFWorld: 611 steps x (2 + notes))
#           alf_eval   this server's ALFWorld arms (ALF_ARMS), --shard over ALF_SHARDS processes each
#           alf_base   ALFWorld JitRL, one stream per room (ALF_JITRL)
#           alf        (boosting -> alf_eval) || alf_base
#           web_boost  (s5090) WebArena boosting, each site published when complete
#           web_eval   this server's WebArena jobs (WEB_JOBS)
#           web        web_boost in parallel with web_eval
#           smoke_offline  no GPU, no vLLM, no site: unit tests, script syntax, the whole ReAct-form path on a fake LLM
#           smoke      small end-to-end run against this server's vLLM (runs/v1r_4s_smoke): one task of this server's
#                      first arm and of JitRL if it runs here (WebArena: after a restore of the site on the last set)
#           status     completed / expected files of every step of this server
#           summary    success-rate tables of this server's results
#           all        (default) check; alf || web
#
# Environment (defaults):  PY=/workspace/venvs/jitrl/bin/python  PYW=/workspace/venvs/webarena/bin/python
#   RUNS=runs/v1r_4s  BOOST=data/v1r_boost  K=3  ALF_SHARDS (s5090 4, r4090 6)  SKIP_RESTORE=0  STAGE=web (s5090: alf | web)
#   STAGE1=0 (1: `all` also runs the stage-1 report after boosting)
#   ALF_MODEL=qwen3-8b  WA_MODEL=qwen3-32b  ALF_TP=1  VLLM_PYTHON=/workspace/venvs/vllm/bin/python
#   JITRL_RELEASE=third_party/jitrl  WA_HOST_ADDR=172.17.0.1
set -euo pipefail
SERVER=${1:?usage: scripts/run_v1r_4s.sh s5090|a3090|b3090|r4090 [phase ...]}
shift
PHASES=("${@:-all}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYW=${PYW:-/workspace/venvs/webarena/bin/python}
export JITRL_RELEASE=${JITRL_RELEASE:-$ROOT/third_party/jitrl}
export WA_HOST_ADDR=${WA_HOST_ADDR:-172.17.0.1}
RUNS=${RUNS:-runs/v1r_4s}
BOOST=${BOOST:-data/v1r_boost}  # the published boosting results (git): every arm on every server reads them
K=${K:-3}
POLICY=think
STAGE=${STAGE:-web}
STAGE1=${STAGE1:-0}
SKIP_RESTORE=${SKIP_RESTORE:-0}
ALF_TP=${ALF_TP:-1}
ALF_MODEL=${ALF_MODEL:-qwen3-8b}
WA_MODEL=${WA_MODEL:-qwen3-32b}
ALF_DEMOS=data/alfworld_room_demos.json  # GUIDE_DEMOS.md: groups = room types, D = pool[:3], validation = pool[3:13]
WEB_DEMOS=${WEB_DEMOS:-data/webarena_demos.json}
RESTORE=$JITRL_RELEASE/experiments/webarena_sd/site_restore.py
MIN_KV=32768

ROOMS=(kitchen living_room bedroom bathroom)
SITES=(shopping reddit shopping_admin gitlab)
# ALF_BOOST / WEB_BOOST: groups boosted here. ALF_ARMS: ALFWorld arms run here. ALF_JITRL: rooms whose JitRL runs here.
# WEB_JOBS: site:job (job = jitrl | ens | ens1 | context | fewshot), in queue order within a site.
# JOB_PORT: site:job -> index into WA_PORTS, for the jobs whose vLLM server is fixed (the others: site + set index).
ALF_BOOST=(); WEB_BOOST=(); ALF_ARMS=(); ALF_JITRL=(); WEB_JOBS=(); SETS=(); WA_PORTS=(); ALF_PORTS=()
declare -A JOB_PORT=()
case "$SERVER:$STAGE" in
  s5090:alf) ALF_BOOST=("${ROOMS[@]}"); ALF_ARMS=(context fewshot); ALF_JITRL=("${ROOMS[@]}")
             ALF_PORTS=(8004 8006); SERVE=alf2; ALF_SHARDS=${ALF_SHARDS:-4} ;;
  s5090:web) SETS=(a b c); WEB_BOOST=("${SITES[@]}")
             WEB_JOBS=(reddit:jitrl reddit:ens reddit:ens1 reddit:context reddit:fewshot
                       shopping:jitrl shopping:ens shopping:ens1 shopping:context shopping:fewshot
                       shopping_admin:jitrl shopping_admin:ens gitlab:jitrl gitlab:ens)
             JOB_PORT=([shopping_admin:ens]=0 [gitlab:ens]=1)
             WA_PORTS=(8000 8002); SERVE=wa2 ;;
  a3090:*)   SETS=(a b); WEB_JOBS=(shopping_admin:ens1 gitlab:context gitlab:fewshot)
             JOB_PORT=([shopping_admin:ens1]=0 [gitlab:context]=1 [gitlab:fewshot]=1)
             WA_PORTS=(8000 8002); SERVE=wa_pairs ;;
  b3090:*)   SETS=(a b); WEB_JOBS=(gitlab:ens1 shopping_admin:context shopping_admin:fewshot)
             JOB_PORT=([gitlab:ens1]=0 [shopping_admin:context]=1 [shopping_admin:fewshot]=1)
             WA_PORTS=(8000 8002); SERVE=wa_pairs ;;
  r4090:*)   ALF_ARMS=(ens ens1); ALF_PORTS=(8004 8006); SERVE=alf2; ALF_SHARDS=${ALF_SHARDS:-6} ;;
  *) echo "unknown server / stage: $SERVER $STAGE (s5090 [STAGE=alf|web] | a3090 | b3090 | r4090)" >&2; exit 1 ;;
esac
ALF_SHARDS=${ALF_SHARDS:-4}
WEB_ALL=()  # every site driven here
for _j in "${WEB_JOBS[@]}"; do [[ " ${WEB_ALL[*]:-} " == *" ${_j%%:*} "* ]] || WEB_ALL+=("${_j%%:*}"); done
CLAIMS_DIR=web_claims
[[ $ALF_TP == 2 && ${#ALF_PORTS[@]} -gt 0 ]] && ALF_PORTS=(8004)
uses_alf() { (( ${#ALF_BOOST[@]} + ${#ALF_ARMS[@]} + ${#ALF_JITRL[@]} )); }

alf_port() { echo "${ALF_PORTS[$(( $1 % ${#ALF_PORTS[@]} ))]}"; }
wa_port() { echo "${WA_PORTS[$(( $1 % ${#WA_PORTS[@]} ))]}"; }
ALF_ENV=(env "BOOST_MODEL=$ALF_MODEL")
WA_ENV=(env "BOOST_MODEL=$WA_MODEL")
ALF_WORK=$RUNS/alf_K$K       # boosting work folder (cache, log) and the arms' results (eval/)
WEB_WORK=$RUNS/web_K$K
ALF_PUB=$BOOST/alf_K$K       # published boosting results
WEB_PUB=$BOOST/web_K$K
ALF_BASE=$RUNS/alf_base_K$K
WEB_BASE=$RUNS/web_base_K$K

LOGS=${LOGS:-logs/v1r_4s/$SERVER}
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }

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

site_url() {
  local base off
  case $1 in shopping) base=7770 ;; shopping_admin) base=7780 ;; gitlab) base=8023 ;; reddit) base=9999 ;; esac
  case $2 in a) off=0 ;; b) off=10000 ;; c) off=20000 ;; esac
  echo "http://$WA_HOST_ADDR:$((base + off))/"
}

served_model() { curl -sf -m 5 "localhost:$1/v1/models" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true; }

published() {  # published <dir> <group>: 0 when the group's published boosting result is complete and in ReAct form
  "$PY" -c "import json,sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r.get('status') == 'complete' and r.get('policy') == 'think' else 1)" \
    "$1/$2.json" 2>/dev/null
}

publish() {  # publish <work dir> <published dir> <file>: copy one result file (atomic: readers never see half a file)
  mkdir -p "$2"
  cp "$1/$3" "$2/.$3.tmp" && mv "$2/.$3.tmp" "$2/$3" && say "published $2/$3"
}

needs_boost() { [[ " ${WEB_BOOST[*]:-} " != *" $1 "* ]]; }  # this server reads the site's boosting from git

phase_check() {
  local bad=0 p m f kv set site code g j
  for p in "${WA_PORTS[@]}"; do
    m=$(served_model "$p")
    [[ $m == "$WA_MODEL" ]] && say "ok   vLLM :$p $m" || { say "MISSING/WRONG vLLM :$p (serves '${m:-nothing}', need $WA_MODEL; phase serve)"; bad=1; }
  done
  for p in "${ALF_PORTS[@]}"; do
    m=$(served_model "$p")
    [[ $m == "$ALF_MODEL" ]] && say "ok   vLLM :$p $m" || { say "MISSING/WRONG vLLM :$p (serves '${m:-nothing}', need $ALF_MODEL; phase serve)"; bad=1; }
  done
  for f in vllm_wa*.log vllm_alf*.log; do
    [[ -f $f ]] || continue
    if grep -q "dtype=torch.float16" "$f"; then say "BROKEN $f: float16 server; restart with scripts/serve_vllm.sh (bfloat16)"; bad=1
    elif grep -q "dtype=torch.bfloat16" "$f"; then say "ok   $f bfloat16"; fi
    kv=$(grep -o "GPU KV cache size: [0-9,]* tokens" "$f" | tail -1 | tr -dc '0-9')
    if [[ -n $kv ]]; then
      (( kv >= MIN_KV )) && say "ok   $f KV cache $kv tokens" || { say "SMALL $f KV cache $kv < $MIN_KV tokens (ALF_TP=2 for the 8B)"; bad=1; }
    fi
  done
  for f in "$ALF_DEMOS" "$WEB_DEMOS" data/alfworld_valid_unseen_134.json data/webarena_lite_129.json boost/think.py; do
    [[ -e $f ]] && say "ok   $f" || { say "MISSING $f"; bad=1; }
  done
  if (( ${#ALF_ARMS[@]} )) && ! (( ${#ALF_BOOST[@]} )); then  # the arms read all four rooms' published boosting
    for g in "${ROOMS[@]}"; do
      published "$ALF_PUB" "$g" && say "ok   $ALF_PUB/$g.json" || { say "MISSING $ALF_PUB/$g.json (complete, ReAct form): git pull"; bad=1; }
    done
  fi
  for j in "${WEB_JOBS[@]}"; do
    site=${j%%:*}
    [[ ${j#*:} == jitrl ]] && continue
    needs_boost "$site" || continue
    published "$WEB_PUB" "$site" && say "ok   $WEB_PUB/$site.json ($j)" || { say "MISSING $WEB_PUB/$site.json (complete, ReAct form): git pull"; bad=1; }
  done
  if uses_alf; then
    [[ -d ${ALFWORLD_DATA:-/workspace/alfworld_data} ]] && say "ok   ALFWORLD_DATA" || { say "MISSING ${ALFWORLD_DATA:-/workspace/alfworld_data}"; bad=1; }
    "$PY" -c 'import alfworld, numpy' 2>/dev/null && say "ok   $PY (alfworld)" || { say "BROKEN $PY (import alfworld)"; bad=1; }
  fi
  if (( ${#WEB_ALL[@]} )); then
    for f in "$RESTORE" "$JITRL_RELEASE/experiments/webarena_sd/host/host_restore_connection.json"; do
      [[ -e $f ]] && say "ok   $f" || { say "MISSING $f"; bad=1; }
    done
    "$PYW" -c 'import browsergym.core, numpy' 2>/dev/null && say "ok   $PYW (browsergym)" || { say "BROKEN $PYW (import browsergym)"; bad=1; }
    for set in "${SETS[@]}"; do for site in "${WEB_ALL[@]}"; do
      code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$(site_url "$site" "$set")" || true)
      if [[ $code == 200 || $code == 302 ]]; then say "ok   $site set $set ($code)"; else say "DOWN $site set $set ($(site_url "$site" "$set") -> $code)"; bad=1; fi
    done; done
    if [[ $SKIP_RESTORE != 1 ]]; then
      if "$PYW" "$RESTORE" "${WEB_ALL[0]}" --set "${SETS[0]}" > "$LOGS/check_restore.log" 2>&1; then say "ok   restore connection (plan only)"
      else say "BROKEN restore connection (see $LOGS/check_restore.log)"; bad=1; fi
    fi
  fi
  [[ $bad == 0 ]] && say "check passed" || { say "check FAILED"; return 1; }
}

phase_serve() {
  local p t up=1
  for p in "${WA_PORTS[@]}" "${ALF_PORTS[@]}"; do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null || up=0; done
  if [[ $up == 1 ]]; then say "vLLM already up on ${WA_PORTS[*]} ${ALF_PORTS[*]}"; return 0; fi
  TOPK=${TOPK:-20} ALF_TP=$ALF_TP scripts/serve_vllm.sh "$SERVE"
  for p in "${WA_PORTS[@]}" "${ALF_PORTS[@]}"; do
    for t in $(seq 1 120); do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null && break; sleep 10; done
    curl -sf -m 5 "localhost:$p/v1/models" > /dev/null || { say "vLLM :$p did not come up (see vllm_*.log)"; return 1; }
    say "vLLM :$p up ($(served_model "$p"))"
  done
}

# ---- ALFWorld (Qwen3-8B) ----------------------------------------------------------------------------------------------
alf_boosting() {  # s5090 only: boost every room, then publish all four (the arms need every room's file)
  (( ${#ALF_BOOST[@]} )) || return 0
  local i g
  for i in "${!ALF_BOOST[@]}"; do
    bg "alf_boost_${ALF_BOOST[$i]}" "${ALF_ENV[@]}" "$PY" ver1/boost.py --env alfworld --demos "$ALF_DEMOS" --K "$K" \
       --groups "${ALF_BOOST[$i]}" --policy "$POLICY" --port "$(alf_port "$i")" --out "$ALF_WORK"
  done
  join || return 1
  for g in "${ALF_BOOST[@]}"; do publish "$ALF_WORK" "$ALF_PUB" "$g.json" || return 1; done
}

phase_alf_stage1() {  # a report only: validation = the demonstrations after D (pool[K:K+10])
  (( ${#ALF_BOOST[@]} )) || return 0
  bg alf_stage1 "${ALF_ENV[@]}" "$PY" ver1/stage1.py --env alfworld --boost "$ALF_WORK" --demos "$ALF_DEMOS" --val_from "$K" \
     --n_val 10 --policy "$POLICY" --port "$(alf_port 0)" --report "stage1_${SERVER}.json"
  join && publish "$ALF_WORK" "$ALF_PUB" "stage1_${SERVER}.json"
}

phase_alf_boost() { alf_boosting; }

phase_alf_eval() {
  (( ${#ALF_ARMS[@]} )) || return 0
  local arm s n=0 g
  for g in "${ROOMS[@]}"; do
    published "$ALF_PUB" "$g" || { say "MISSING $ALF_PUB/$g.json: the arms need every room's boosting"; return 1; }
  done
  for arm in "${ALF_ARMS[@]}"; do
    for s in $(seq 0 $((ALF_SHARDS - 1))); do
      bg "alf_eval_${arm}_$s" "${ALF_ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$ALF_PUB" --demos "$ALF_DEMOS" \
         --arm "$arm" --policy "$POLICY" --port "$(alf_port "$n")" --shard "$s/$ALF_SHARDS" --out "$ALF_WORK/eval"
      n=$((n + 1))
    done
  done
  join
}

phase_alf_base() {  # JitRL: one stream per room, its memory runs through the room's tasks in plan order
  (( ${#ALF_JITRL[@]} )) || return 0
  local i
  for i in "${!ALF_JITRL[@]}"; do
    bg "alf_base_jitrl_${ALF_JITRL[$i]}" "${ALF_ENV[@]}" "$PY" -m baselines.run --env alfworld --method jitrl \
       --group "${ALF_JITRL[$i]}" --demos "$ALF_DEMOS" --K "$K" --policy "$POLICY" --port "$(alf_port "$i")" --out "$ALF_BASE"
  done
  join
}

phase_alf() {  # (boosting -> the arms; with STAGE1=1 the stage-1 report beside them) || JitRL
  uses_alf || return 0
  ( alf_boosting || exit 1
    s=
    if [[ $STAGE1 == 1 ]]; then ( phase_alf_stage1 ) & s=$!; fi
    phase_alf_eval && e=0 || e=1
    if [[ -n $s ]]; then wait $s || say "ALFWorld stage 1 FAILED (a report only)"; fi
    exit $e ) & local a=$!
  ( phase_alf_base ) & local b=$!
  local fail=0
  wait $a || { say "ALFWorld ver1 FAILED"; fail=1; }
  wait $b || { say "ALFWorld JitRL FAILED"; fail=1; }
  return $fail
}

# ---- WebArena (Qwen3-32B-AWQ) ----------------------------------------------------------------------------------------
phase_web_demos() {
  (( ${#WEB_ALL[@]} + ${#WEB_BOOST[@]} )) || return 0
  [[ -f $WEB_DEMOS ]] || { say "MISSING $WEB_DEMOS: git pull (GUIDE_DEMOS.md)"; return 1; }
  local site n
  for site in "${WEB_ALL[@]}" "${WEB_BOOST[@]}"; do
    n=$("$PYW" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['groups'].get(sys.argv[2], [])))" "$WEB_DEMOS" "$site") || return 1
    (( n >= K )) || { say "$site has $n < K=$K demonstrations in $WEB_DEMOS"; return 1; }
  done
}

web_boost_one() {  # web_boost_one <site> <port>: boost one site and publish it at once (its arms are waiting)
  "${WA_ENV[@]}" "$PYW" ver1/boost.py --env webarena --demos "$WEB_DEMOS" --K "$K" --groups "$1" --policy "$POLICY" \
    --port "$2" --out "$WEB_WORK" || return 1
  publish "$WEB_WORK" "$WEB_PUB" "$1.json"
}

web_boosting() {  # s5090 only
  (( ${#WEB_BOOST[@]} )) || return 0
  rm -f "$LOGS/web_boost.failed"
  local i
  phase_web_demos || { touch "$LOGS/web_boost.failed"; return 1; }
  for i in "${!WEB_BOOST[@]}"; do
    published "$WEB_PUB" "${WEB_BOOST[$i]}" && { say "boosting of ${WEB_BOOST[$i]} is published already"; continue; }
    bg "web_boost_${WEB_BOOST[$i]}" web_boost_one "${WEB_BOOST[$i]}" "$(wa_port "$i")"
  done
  join || { touch "$LOGS/web_boost.failed"; return 1; }
}

phase_web_stage1() {  # a report only; the arms do not wait for it
  (( ${#WEB_BOOST[@]} )) || return 0
  bg web_stage1 "${WA_ENV[@]}" "$PYW" ver1/stage1.py --env webarena --boost "$WEB_WORK" --demos "$WEB_DEMOS" --val_from "$K" \
     --n_val 10 --policy "$POLICY" --port "$(wa_port 1)" --report "stage1_${SERVER}.json"
  join && publish "$WEB_WORK" "$WEB_PUB" "stage1_${SERVER}.json"
}

phase_web_boost() {
  web_boosting || return 1
  if [[ $STAGE1 == 1 ]]; then phase_web_stage1 || say "WebArena stage 1 FAILED (a report only)"; fi
}

job_dir() {  # job_dir <job> <site>: the result folder of one job
  if [[ $1 == jitrl ]]; then echo "$WEB_BASE/jitrl/$2"; else echo "$WEB_WORK/eval/$1/$2"; fi
}

web_job() {  # web_job <job> <site> <set> <port>: JitRL or one ver1 arm on all tasks of one site, on one container set
  local job=$1 site=$2 set=$3 p=$4
  if [[ $job == jitrl ]]; then
    "${WA_ENV[@]}" "$PYW" -m baselines.run --env webarena --method jitrl --group "$site" --site_set "$set" \
      --demos "$WEB_DEMOS" --K "$K" --policy "$POLICY" --port "$p" --out "$WEB_BASE" || return 1
  else
    "${WA_ENV[@]}" "$PYW" ver1/evaluate.py --env webarena --boost "$WEB_PUB" --demos "$WEB_DEMOS" --arm "$job" \
      --policy "$POLICY" --site "$site" --site_set "$set" --port "$p" --out "$WEB_WORK/eval" || return 1
  fi
  mkdir -p "$(job_dir "$job" "$site")"
  touch "$(job_dir "$job" "$site")/.complete"
}

site_jobs() {  # site_jobs <site>: this server's jobs of the site, in queue order
  local j
  for j in "${WEB_JOBS[@]}"; do [[ ${j%%:*} == "$1" ]] && echo "${j#*:}"; done
  return 0
}

web_set_worker() {  # web_set_worker <site> <site index> <set index>: this set takes the site's next unclaimed job
  local site=$1 set=${SETS[$3]} p job waiting claim jobs
  p=$(wa_port $(($2 + $3)))
  mapfile -t jobs < <(site_jobs "$site")
  while :; do
    waiting=0; claim=
    for job in "${jobs[@]}"; do
      [[ -f "$(job_dir "$job" "$site")/.complete" ]] && continue
      [[ -d "$LOGS/$CLAIMS_DIR/$site/$job" ]] && continue
      if [[ $job != jitrl ]] && ! published "$WEB_PUB" "$site"; then waiting=1; continue; fi  # an arm needs the boosting
      mkdir "$LOGS/$CLAIMS_DIR/$site/$job" 2> /dev/null || continue  # another set took it
      claim=$job
      break
    done
    if [[ -z $claim ]]; then
      (( waiting )) || return 0
      needs_boost "$site" && { say "web $site set $set: $WEB_PUB/$site.json is missing (git pull); its arms are not run"; return 1; }
      [[ -f "$LOGS/web_boost.failed" ]] && { say "web $site set $set: boosting failed, ver1's arms not run"; return 1; }
      sleep "${POLL_SECONDS:-60}"
      continue
    fi
    if [[ $SKIP_RESTORE != 1 ]]; then
      say "restore $site set $set before $claim"
      "$PYW" "$RESTORE" "$site" --set "$set" --execute > "$LOGS/restore_${site}_${set}.log" 2>&1 \
        || { say "FAILED restore $site set $set (see $LOGS/restore_${site}_${set}.log)"; return 1; }
    fi
    p=$(wa_port "${JOB_PORT[$site:$claim]:-$(($2 + $3))}")
    say "start web $claim $site set $set :$p"
    if web_job "$claim" "$site" "$set" "$p" >> "$LOGS/web_${claim}_${site}.log" 2>&1; then say "done  web $claim $site"
    else say "FAILED web $claim $site (see $LOGS/web_${claim}_${site}.log)"; return 1; fi
  done
}

phase_web_eval() {  # one invocation per server at a time: the claims of an earlier invocation are dropped
  (( ${#WEB_ALL[@]} )) || return 0
  phase_web_demos || return 1
  rm -rf "${LOGS:?}/$CLAIMS_DIR"
  local s i pids=() fail=0 p
  for s in "${!WEB_ALL[@]}"; do
    mkdir -p "$LOGS/$CLAIMS_DIR/${WEB_ALL[$s]}"
    for i in "${!SETS[@]}"; do
      ( web_set_worker "${WEB_ALL[$s]}" "$s" "$i" ) & pids+=($!)
    done
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  return $fail
}

phase_web() {
  (( ${#WEB_ALL[@]} + ${#WEB_BOOST[@]} )) || return 0
  phase_web_demos || return 1
  ( phase_web_boost ) & local b=$!
  ( phase_web_eval ) & local e=$!
  local fail=0
  wait $b || { say "WebArena boosting FAILED"; fail=1; }
  wait $e || { say "WebArena evaluation FAILED"; fail=1; }
  return $fail
}

# ---- smoke, status, summary ------------------------------------------------------------------------------------------
phase_smoke_offline() {  # no GPU (CUDA hidden), no vLLM, no site
  local out=runs/v1r_4s_smoke_offline f
  for f in tests/test_*.py; do
    CUDA_VISIBLE_DEVICES= "$PY" "$f" > "$LOGS/smoke_offline_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED"; return 1; }
  done
  say "unit tests ok"
  bash -n scripts/run_v1r_4s.sh && bash -n scripts/serve_vllm.sh && say "script syntax ok"
  rm -rf "$out"
  if uses_alf; then
    CUDA_VISIBLE_DEVICES= "$PY" tests/smoke_think_offline.py alfworld "$out/alf" > "$LOGS/smoke_offline_alf.log" 2>&1 \
      || { say "offline ALFWorld ReAct-form path FAILED (see $LOGS/smoke_offline_alf.log)"; return 1; }
    grep -E "^alfworld " "$LOGS/smoke_offline_alf.log" || true
  fi
  if (( ${#WEB_ALL[@]} )); then
    CUDA_VISIBLE_DEVICES= "$PYW" tests/smoke_think_offline.py webarena "$out/web" > "$LOGS/smoke_offline_web.log" 2>&1 \
      || { say "offline WebArena ReAct-form path FAILED (see $LOGS/smoke_offline_web.log)"; return 1; }
    grep -E "^webarena " "$LOGS/smoke_offline_web.log" || true
  fi
  say "smoke_offline done (fake LLM; outputs in $out)"
}

phase_smoke() {  # against this server's vLLM; outputs in runs/v1r_4s_smoke, separate from the real run
  local out=runs/v1r_4s_smoke
  phase_smoke_offline || return 1
  if (( ${#ALF_ARMS[@]} )); then  # one task of this server's first arm, on the published boosting
    bg smoke_alf_eval "${ALF_ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$ALF_PUB" --demos "$ALF_DEMOS" \
       --arm "${ALF_ARMS[0]}" --limit 1 --policy "$POLICY" --port "$(alf_port 0)" --out "$out/alf/eval"
  fi
  if (( ${#ALF_JITRL[@]} )); then
    bg smoke_alf_jitrl "${ALF_ENV[@]}" "$PY" -m baselines.run --env alfworld --method jitrl --group living_room \
       --demos "$ALF_DEMOS" --K "$K" --limit 1 --policy "$POLICY" --port "$(alf_port 1)" --out "$out/alf_base"
  fi
  join || return 1
  if (( ${#WEB_ALL[@]} )); then
    "$PYW" - "${SETS[0]}" > "$LOGS/smoke_web_imports.log" 2>&1 <<'PYEOF' || { say "WebArena imports BROKEN (see $LOGS/smoke_web_imports.log)"; return 1; }
import sys
sys.path.insert(0, '.'); import baselines.run  # noqa: F401  (imports ver1/v1common after the boost package)
from boost.envs import webarena as W
W.setup(8000, sys.argv[1])
import common, evaluate, site_restore  # noqa: E401,F401
assert hasattr(common, 'load_env') and hasattr(evaluate, 'TaskEvaluator'), (common.__file__, evaluate.__file__)
PYEOF
    say "WebArena imports ok"
    local j site job last=${SETS[${#SETS[@]}-1]}
    for j in "${WEB_JOBS[@]}"; do  # the first arm whose boosting is published, else JitRL
      site=${j%%:*}; job=${j#*:}
      [[ $job == jitrl ]] || published "$WEB_PUB" "$site" || continue
      break
    done
    [[ $SKIP_RESTORE == 1 ]] || "$PYW" "$RESTORE" "$site" --set "$last" --execute > "$LOGS/smoke_restore.log" 2>&1 \
      || { say "smoke restore FAILED (see $LOGS/smoke_restore.log)"; return 1; }
    if [[ $job == jitrl ]]; then
      bg smoke_web_jitrl "${WA_ENV[@]}" "$PYW" -m baselines.run --env webarena --method jitrl --group "$site" \
         --site_set "$last" --demos "$WEB_DEMOS" --K "$K" --limit 1 --policy "$POLICY" --port "$(wa_port 0)" --out "$out/web_base"
    else
      bg "smoke_web_$job" "${WA_ENV[@]}" "$PYW" ver1/evaluate.py --env webarena --boost "$WEB_PUB" --demos "$WEB_DEMOS" \
         --arm "$job" --limit 1 --policy "$POLICY" --site "$site" --site_set "$last" --port "$(wa_port 0)" --out "$out/web/eval"
    fi
    join || return 1
  fi
  "$PY" - "$out" <<'PYEOF'
import glob, json, sys
out = sys.argv[1]
for f in sorted(glob.glob(f'{out}/**/task_*.json', recursive=True)):
    d = json.load(open(f))
    n = max(1, len(d['steps']))
    print(f"{d.get('method', d.get('arm'))} {d['env']}: policy={d.get('policy', 'score')} task {d.get('index', d.get('task_id'))} "
          f"success={d['success']} steps={len(d['steps'])} {d['elapsed_seconds'] / n:.1f} s/step")
PYEOF
  say "smoke done (outputs in $out)"
}

phase_status() {
  "$PY" - "$RUNS" "$K" "$BOOST" "${ALF_ARMS[*]:-}" "${ALF_JITRL[*]:-}" "${WEB_JOBS[*]:-}" <<'PYEOF'
import collections, glob, json, os, sys
runs, K, pub = sys.argv[1], sys.argv[2], sys.argv[3]
alf_arms, alf_jitrl, web_jobs = sys.argv[4].split(), sys.argv[5].split(), [j.split(':') for j in sys.argv[6].split()]
plan = json.load(open('data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen_all']
n_alf = collections.Counter(t['room_type'] for t in plan)
lite = collections.Counter(r['site'] for r in json.load(open('data/webarena_lite_129.json'))['splits']['lite'])
def boosted(d, groups):
    out = []
    for g in groups:
        f = f'{d}/{g}.json'
        if os.path.exists(f):
            r = json.load(open(f))
            out.append(f"{g}:{r['status']}({sum(x['alpha'] > 0 for x in r['feedbacks'])} notes)")
        else:
            out.append(f'{g}:-')
    return ' '.join(out)
print(f"published boosting  alf {boosted(f'{pub}/alf_K{K}', ['kitchen', 'living_room', 'bedroom', 'bathroom'])}")
print(f"published boosting  web {boosted(f'{pub}/web_K{K}', ['shopping', 'reddit', 'shopping_admin', 'gitlab'])}")
for arm in alf_arms:
    print(f"alf {arm:8s} {len(glob.glob(f'{runs}/alf_K{K}/eval/{arm}/task_*.json'))}/{len(plan)}")
if alf_jitrl:
    print('alf jitrl    ' + ' '.join(f"{g} {len(glob.glob(f'{runs}/alf_base_K{K}/jitrl/{g}/task_*.json'))}/{n_alf[g]}" for g in alf_jitrl))
for site, job in web_jobs:
    d = f'{runs}/web_base_K{K}/jitrl/{site}' if job == 'jitrl' else f'{runs}/web_K{K}/eval/{job}/{site}'
    done = ' complete' if os.path.exists(f'{d}/.complete') else ''
    print(f"web {site:15s} {job:8s} {len(glob.glob(f'{d}/task_*.json'))}/{lite[site]}{done}")
PYEOF
}

phase_summary() {
  local d
  for d in "$ALF_PUB" "$WEB_PUB"; do
    [[ -d $d ]] && { echo "== $d (boosting)"; "$PY" analysis/summarize.py boost "$d" || true; }
  done
  for d in "$ALF_WORK/eval" "$WEB_WORK/eval"; do
    [[ -d $d ]] && { echo "== $d"; "$PY" analysis/summarize.py ver1 "$d" || true; }
  done
  for d in "$ALF_BASE" "$WEB_BASE"; do
    [[ -d $d ]] && { echo "== $d (JitRL)"; "$PY" analysis/summarize.py ver1 "$d" || true; }
  done
}

phase_all() {
  phase_check || return 1
  ( phase_alf ) & local a=$!
  ( phase_web ) & local w=$!
  local fail=0
  wait $a || { say "ALFWorld pipeline FAILED"; fail=1; }
  wait $w || { say "WebArena pipeline FAILED"; fail=1; }
  local tag=; [[ $SERVER == s5090 ]] && tag=" (stage $STAGE)"
  [[ $fail == 0 ]] && say "COMPLETE $SERVER$tag" || return 1
}

for ph in "${PHASES[@]}"; do
  declare -F "phase_$ph" > /dev/null || { echo "unknown phase: $ph" >&2; exit 1; }
  say "=== $SERVER phase $ph (git $(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo ', uncommitted changes'))"
  "phase_$ph"
done
