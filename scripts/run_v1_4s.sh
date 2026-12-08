#!/usr/bin/env bash
# ver1 (K = 3) and its K-shot baselines on four servers. WebArena-Lite: Qwen3-32B-AWQ (bf16). ALFWorld: Qwen3-8B (bf16).
# Groups (GUIDE_DEMOS.md): ALFWorld room types, WebArena sites. Every test task is solved once. See GUIDE_v1_4s.md.
#
#   scripts/run_v1_4s.sh <server> [phase ...]          (run under tmux/nohup; every step resumes where it stopped)
#
# Layout (2026-12-08; costs measured on earlier runs: a WebArena JitRL task takes ~5x a ReAct task, a ver1 arm ~1x):
#   server  GPUs / vLLM (scripts/serve_vllm.sh)             sets   WebArena (32B)                                  ALFWorld (8B)
#   s5090   2 x 5090, wa2: 32B :8000, :8002                 a b c  shopping: ver1 + jitrl, ace, react              -
#                                                                  reddit: everything
#   a3090   4 x 3090, wa_pairs: 32B tp2 :8000, :8002        a b    shopping_admin: ver1                            -
#                                                                  gitlab: 5 baselines; shopping: awm
#   b3090   4 x 3090, wa_pairs                              a b    gitlab: ver1                                    -
#                                                                  shopping_admin: 5 baselines; shopping: reasoningbank
#   r4090   2 x 4090, alf2: 8B :8004, :8006                 -      -                                               all 4 rooms
# - r4090 has no WebArena containers, so it takes all of ALFWorld; the 3090 servers then give all four GPUs to the 32B
#   model (one tp2 server per container set, as in every earlier timing) and run no ALFWorld.
# - ver1 of a site (boosting, stage 1, the 4 arms and the 4 no-few-shot arms) runs on one server (WEB_SITES): the arms
#   need that server's boosting result. A baseline needs only the site's containers, so the baselines of a site run
#   on another server (WEB_BASE_JOBS): each 3090 server then drives two or three sites at once (4-5 concurrent episodes
#   on its two 32B servers, instead of 2).
# - Per site, a free container set takes the site's next unclaimed job (JitRL first: it is the longest), restoring the
#   site before each job; ver1's arms become ready when the site's boosting is complete. The two lightest baselines
#   (TAIL: reasoningbank, react) come last in every queue.
# - r4090 after its ALFWorld (its two GPUs hold either two 8B servers or one 32B tp2 server, so it cannot do both at
#   once; it has container sets a b): each WebArena server hands over the TAIL jobs it has not started,
#       scripts/run_v1_4s.sh <server> give        -> prints TAKE="site:baseline ..."
#   and r4090, with its 8B servers stopped, runs them on one 32B tp2 server (serve mode wa_tp):
#       TAKE="<the three lists joined>" scripts/run_v1_4s.sh r4090 serve check web
#   A job handed over is never started by its first server (logs/.../web_given), also after a restart. The handover
#   is optional: without it every job still runs on its first server.
#   phase   check      endpoints (served model, bf16, KV cache), embedding server, data, venvs, site URLs, restore
#                      connection (changes nothing)
#           serve      start this server's vLLM and the CPU embedding server (ReasoningBank), wait until all answer
#           alf_boost  ALFWorld boosting (+ --no_fewshot ablation) and stage 1
#           alf_eval   ALFWorld evaluation of ver1's 4 arms (+ 4 ablation arms), --shard over ALF_SHARDS processes
#           alf_base   ALFWorld baselines: one stream per (method, room); no dependency on boosting
#           web_demos  check the shared pool data/webarena_demos.json
#           web_boost  WebArena boosting (+ ablation) and stage 1
#           web_eval   WebArena jobs of this server (baselines of WEB_BASE_JOBS, ver1's arms of WEB_SITES): per site,
#                      a free container set takes the next unclaimed job and restores the site before it
#           web        web_demos, then web_boost in parallel with web_eval
#           give       hand this server's unstarted TAIL baselines (or GIVE="site:baseline ...") over to r4090
#           smoke_offline  no GPU, no vLLM, no site: unit tests, script syntax, baselines end to end on a fake LLM
#                      (ALFWorld on real games, WebArena on a fake runner)
#           smoke      small end-to-end test against this server's vLLM (runs/v1_4s_smoke): ALFWorld boost T=1 N=2 +
#                      1 eval task + 1 task of each ALFWorld baseline; WebArena imports + 1 task of the react baseline
#           status     completed / expected files of every step of this server
#           summary    success-rate tables of this server's results
#           all        (default) check; ALFWorld ((alf_boost -> alf_eval) || alf_base) || web
#
# Environment (defaults):  PY=/workspace/venvs/jitrl/bin/python  PYW=/workspace/venvs/webarena/bin/python
#   RUNS=runs/v1_4s  K=3  ABLATION=1 (0 = skip the --no_fewshot arms)  ALF_SHARDS=2  SKIP_RESTORE=0
#   BASELINES="react jitrl awm ace reasoningbank" (reflexion, evotest are optional)  ALF_MODEL=qwen3-8b  WA_MODEL=qwen3-32b
#   ALF_TP=1 (2: one 8B tp2 server)  EMBED_PORT=8010  EMBED_THREADS=8  VLLM_PYTHON=/workspace/venvs/vllm/bin/python
#   JITRL_RELEASE=third_party/jitrl  WA_HOST_ADDR=172.17.0.1
#
# Merging: copy runs/v1_4s of the four servers into one tree (file names are per group / task; stage 1 reports are
# stage1_<server>.json), then  python analysis/summarize.py ver1 <dir>  for each eval / baseline folder.
set -euo pipefail
SERVER=${1:?usage: scripts/run_v1_4s.sh s5090|a3090|b3090|r4090 [phase ...]}
shift
PHASES=("${@:-all}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYW=${PYW:-/workspace/venvs/webarena/bin/python}
export JITRL_RELEASE=${JITRL_RELEASE:-$ROOT/third_party/jitrl}
export WA_HOST_ADDR=${WA_HOST_ADDR:-172.17.0.1}
RUNS=${RUNS:-runs/v1_4s}
K=${K:-3}
ABLATION=${ABLATION:-1}
ALF_SHARDS=${ALF_SHARDS:-2}
SKIP_RESTORE=${SKIP_RESTORE:-0}
ALF_TP=${ALF_TP:-1}
ALF_MODEL=${ALF_MODEL:-qwen3-8b}
WA_MODEL=${WA_MODEL:-qwen3-32b}
read -r -a BASELINES <<< "${BASELINES:-react jitrl awm ace reasoningbank}"
EMBED_PORT=${EMBED_PORT:-8010}
EMBED_THREADS=${EMBED_THREADS:-8}
VLLM_PYTHON=${VLLM_PYTHON:-/workspace/venvs/vllm/bin/python}
export EMBED_URL=http://localhost:$EMBED_PORT
uses_rb() { [[ " ${BASELINES[*]} " == *" reasoningbank "* ]]; }
ALF_DEMOS=data/alfworld_room_demos.json  # GUIDE_DEMOS.md: groups = room types, D = pool[:3], validation = pool[3:13]
WEB_DEMOS=${WEB_DEMOS:-data/webarena_demos.json}
RESTORE=$JITRL_RELEASE/experiments/webarena_sd/site_restore.py
MIN_KV=32768

ROOMS=(kitchen living_room bedroom bathroom)
case "$SERVER" in  # WEB_SITES: sites whose ver1 runs here; WEB_BASE_JOBS: site:baseline, longest first within a site
  s5090) SETS=(a b c); WEB_SITES=(shopping reddit); ALF_GROUPS=(); ALF_BASE_GROUPS=()
         WEB_BASE_JOBS=(shopping:jitrl shopping:ace shopping:react
                        reddit:jitrl reddit:ace reddit:awm reddit:reasoningbank reddit:react)
         WA_PORTS=(8000 8002); ALF_PORTS=(); SERVE=wa2 ;;
  a3090) SETS=(a b); WEB_SITES=(shopping_admin); ALF_GROUPS=(); ALF_BASE_GROUPS=()
         WEB_BASE_JOBS=(gitlab:jitrl gitlab:ace gitlab:awm gitlab:reasoningbank gitlab:react shopping:awm)
         WA_PORTS=(8000 8002); ALF_PORTS=(); SERVE=wa_pairs ;;
  b3090) SETS=(a b); WEB_SITES=(gitlab); ALF_GROUPS=(); ALF_BASE_GROUPS=()
         WEB_BASE_JOBS=(shopping_admin:jitrl shopping_admin:ace shopping_admin:awm shopping_admin:reasoningbank
                        shopping_admin:react shopping:reasoningbank)
         WA_PORTS=(8000 8002); ALF_PORTS=(); SERVE=wa_pairs ;;
  r4090) if [[ -n ${TAKE:-} ]]; then  # second phase, after ALFWorld: the WebArena baselines handed over by `give`
           SETS=(a b); WEB_SITES=(); read -r -a WEB_BASE_JOBS <<< "$TAKE"; ALF_GROUPS=(); ALF_BASE_GROUPS=()
           WA_PORTS=(8000); ALF_PORTS=(); SERVE=wa_tp
         else
           SETS=(); WEB_SITES=(); WEB_BASE_JOBS=(); ALF_GROUPS=("${ROOMS[@]}"); ALF_BASE_GROUPS=("${ROOMS[@]}")
           WA_PORTS=(); ALF_PORTS=(8004 8006); SERVE=alf2
         fi ;;
  *) echo "unknown server: $SERVER (s5090 | a3090 | b3090 | r4090)" >&2; exit 1 ;;
esac
WEB_JOBS=(); WEB_ALL=("${WEB_SITES[@]}")  # WEB_JOBS: the baseline jobs in BASELINES; WEB_ALL: every site driven here
for _j in "${WEB_BASE_JOBS[@]}"; do
  [[ " ${BASELINES[*]} " == *" ${_j#*:} "* ]] || continue
  WEB_JOBS+=("$_j")
  [[ " ${WEB_ALL[*]:-} " == *" ${_j%%:*} "* ]] || WEB_ALL+=("${_j%%:*}")
done
CLAIMS_DIR=web_claims
GIVEN_DIR=web_given
TAIL=(reasoningbank react)  # the lightest baselines: last in a site's queue, so r4090 can take them after ALFWorld
[[ $ALF_TP == 2 && ${#ALF_PORTS[@]} -gt 0 ]] && ALF_PORTS=(8004)

VARIANTS=(main)
[[ "$ABLATION" == 1 ]] && VARIANTS+=(nofs)
suffix() { [[ $1 == nofs ]] && echo _nofs || true; }
boost_flag() { [[ $1 == nofs ]] && echo --no_fewshot || true; }
eval_demos() { [[ $1 == nofs ]] && echo none || echo all; }
alf_port() { echo "${ALF_PORTS[$(( $1 % ${#ALF_PORTS[@]} ))]}"; }
wa_port() { echo "${WA_PORTS[$(( $1 % ${#WA_PORTS[@]} ))]}"; }
ALF_ENV=(env "BOOST_MODEL=$ALF_MODEL")
WA_ENV=(env "BOOST_MODEL=$WA_MODEL")
ALF_BASE=$RUNS/alf_base_K$K
WEB_BASE=$RUNS/web_base_K$K

LOGS=${LOGS:-logs/v1_4s/$SERVER}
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

phase_check() {
  local bad=0 p m f kv set site code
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
  if uses_rb; then
    curl -sf -m 5 "$EMBED_URL/health" > /dev/null && say "ok   embedding server :$EMBED_PORT ($(curl -sf -m 5 "$EMBED_URL/health"))" \
      || { say "MISSING embedding server :$EMBED_PORT (phase serve; ReasoningBank)"; bad=1; }
  fi
  for f in "$ALF_DEMOS" data/alfworld_valid_unseen_134.json data/webarena_lite_129.json; do
    [[ -e $f ]] && say "ok   $f" || { say "MISSING $f"; bad=1; }
  done
  if (( ${#ALF_GROUPS[@]} + ${#ALF_BASE_GROUPS[@]} )); then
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

phase_embed() {  # CPU only (GPUs hidden); one per server, shared by every ReasoningBank stream
  uses_rb || return 0
  if curl -sf -m 5 "$EMBED_URL/health" > /dev/null; then say "embedding server already up on :$EMBED_PORT"; return 0; fi
  CUDA_VISIBLE_DEVICES= nohup "$VLLM_PYTHON" baselines/embed_server.py --port "$EMBED_PORT" --threads "$EMBED_THREADS" \
    > embed_server.log 2>&1 &
  local t
  for t in $(seq 1 90); do curl -sf -m 5 "$EMBED_URL/health" > /dev/null && break; sleep 10; done
  curl -sf -m 5 "$EMBED_URL/health" > /dev/null || { say "embedding server :$EMBED_PORT did not come up (see embed_server.log)"; return 1; }
  say "embedding server :$EMBED_PORT up ($(grep -m1 loaded embed_server.log || true))"
}

phase_serve() {
  phase_embed || return 1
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
phase_alf_boost() {
  (( ${#ALF_GROUPS[@]} )) || return 0
  local v i off
  for v in "${VARIANTS[@]}"; do
    for i in "${!ALF_GROUPS[@]}"; do
      off=0; [[ $v == nofs ]] && off=1
      bg "alf_boost_${v}_${ALF_GROUPS[$i]}" "${ALF_ENV[@]}" "$PY" ver1/boost.py --env alfworld --demos "$ALF_DEMOS" --K "$K" \
         --groups "${ALF_GROUPS[$i]}" $(boost_flag $v) --port "$(alf_port $((i + off)))" --out "$RUNS/alf_K${K}$(suffix $v)"
    done
  done
  join || return 1
  for i in "${!VARIANTS[@]}"; do
    v=${VARIANTS[$i]}
    bg "alf_stage1_$v" "${ALF_ENV[@]}" "$PY" ver1/stage1.py --env alfworld --boost "$RUNS/alf_K${K}$(suffix $v)" \
       --demos "$ALF_DEMOS" --val_from "$K" --n_val 10 --eval_demos "$(eval_demos $v)" --port "$(alf_port $i)" \
       --report "stage1_${SERVER}.json"
  done
  join
}

phase_alf_eval() {
  (( ${#ALF_GROUPS[@]} )) || return 0
  local v arm s p
  for v in "${VARIANTS[@]}"; do
    for arm in fewshot context ens1 ens; do
      case "$v:$arm" in main:fewshot|main:context|nofs:ens1|nofs:ens) p=$(alf_port 0) ;; *) p=$(alf_port 1) ;; esac
      for s in $(seq 0 $((ALF_SHARDS - 1))); do
        bg "alf_eval_${v}_${arm}_$s" "${ALF_ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$RUNS/alf_K${K}$(suffix $v)" \
           --demos "$ALF_DEMOS" --arm "$arm" --eval_demos "$(eval_demos $v)" --port "$p" --shard "$s/$ALF_SHARDS" \
           --out "$RUNS/alf_K${K}$(suffix $v)/eval"
      done
    done
  done
  join
}

phase_alf_base() {  # one stream per (method, room): the method's memory runs through the room's tasks in plan order
  (( ${#ALF_BASE_GROUPS[@]} )) || return 0
  local m i n=0
  for m in "${BASELINES[@]}"; do
    for i in "${!ALF_BASE_GROUPS[@]}"; do
      bg "alf_base_${m}_${ALF_BASE_GROUPS[$i]}" "${ALF_ENV[@]}" "$PY" -m baselines.run --env alfworld --method "$m" \
         --group "${ALF_BASE_GROUPS[$i]}" --demos "$ALF_DEMOS" --K "$K" --port "$(alf_port $n)" --out "$ALF_BASE"
      n=$((n + 1))
    done
  done
  join
}

phase_alf() {
  (( ${#ALF_GROUPS[@]} + ${#ALF_BASE_GROUPS[@]} )) || return 0
  ( phase_alf_boost && phase_alf_eval ) & local a=$!
  ( phase_alf_base ) & local b=$!
  local fail=0
  wait $a || { say "ALFWorld ver1 FAILED"; fail=1; }
  wait $b || { say "ALFWorld baselines FAILED"; fail=1; }
  return $fail
}

# ---- WebArena (Qwen3-32B-AWQ) ----------------------------------------------------------------------------------------
phase_web_demos() {
  (( ${#WEB_ALL[@]} )) || return 0
  [[ -f $WEB_DEMOS ]] || { say "MISSING $WEB_DEMOS: git pull (GUIDE_DEMOS.md)"; return 1; }
  local site n
  for site in "${WEB_ALL[@]}"; do
    n=$("$PYW" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['groups'].get(sys.argv[2], [])))" "$WEB_DEMOS" "$site") || return 1
    say "web demos $site: $n in $WEB_DEMOS"
    (( n >= K )) || { say "$site has $n < K=$K demonstrations in $WEB_DEMOS"; return 1; }
    (( n >= K + 10 )) || say "warning: $site has $n < K+10 demonstrations, stage 1 validates on $((n - K))"
  done
}

phase_web_boost() {
  (( ${#WEB_SITES[@]} )) || return 0
  rm -f "$LOGS/web_boost.failed"
  local v i off
  phase_web_demos || { touch "$LOGS/web_boost.failed"; return 1; }
  for v in "${VARIANTS[@]}"; do
    for i in "${!WEB_SITES[@]}"; do
      off=0; [[ $v == nofs ]] && off=1
      bg "web_boost_${v}_${WEB_SITES[$i]}" "${WA_ENV[@]}" "$PYW" ver1/boost.py --env webarena --demos "$WEB_DEMOS" --K "$K" \
         --groups "${WEB_SITES[$i]}" $(boost_flag $v) --port "$(wa_port $((i + off)))" --out "$RUNS/web_K${K}$(suffix $v)"
    done
  done
  join || { touch "$LOGS/web_boost.failed"; return 1; }
  for i in "${!VARIANTS[@]}"; do  # validation = the demonstrations after D (pool[K:K+10])
    v=${VARIANTS[$i]}
    bg "web_stage1_$v" "${WA_ENV[@]}" "$PYW" ver1/stage1.py --env webarena --boost "$RUNS/web_K${K}$(suffix $v)" \
       --demos "$WEB_DEMOS" --val_from "$K" --n_val 10 --eval_demos "$(eval_demos $v)" --port "$(wa_port $i)" \
       --report "stage1_${SERVER}.json"
  done
  join  # stage 1 is a report only; the evaluation does not wait for it
}

boost_complete() {  # boost_complete <variant> <site>: 0 when the site's boosting file is complete
  "$PYW" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('status') == 'complete' else 1)" \
    "$RUNS/web_K${K}$(suffix $1)/$2.json" 2>/dev/null
}

job_done() {  # job_done <kind:name> <site>
  local kind=${1%%:*} name=${1#*:}
  if [[ $kind == base ]]; then [[ -f "$WEB_BASE/$name/$2/.complete" ]]
  else [[ -f "$RUNS/web_K${K}$(suffix $kind)/eval/$name/$2/.complete" ]]; fi
}

web_job() {  # web_job <kind:name> <site> <set> <port>: one baseline or one ver1 arm on one site and container set
  local kind=${1%%:*} name=${1#*:} site=$2 set=$3 p=$4 out
  if [[ $kind == base ]]; then
    "${WA_ENV[@]}" "$PYW" -m baselines.run --env webarena --method "$name" --group "$site" --site_set "$set" \
      --demos "$WEB_DEMOS" --K "$K" --port "$p" --out "$WEB_BASE" || return 1
    touch "$WEB_BASE/$name/$site/.complete"
  else
    out="$RUNS/web_K${K}$(suffix $kind)/eval"
    "${WA_ENV[@]}" "$PYW" ver1/evaluate.py --env webarena --boost "$RUNS/web_K${K}$(suffix $kind)" --demos "$WEB_DEMOS" \
      --arm "$name" --eval_demos "$(eval_demos $kind)" --site "$site" --site_set "$set" --port "$p" --out "$out" || return 1
    mkdir -p "$out/$name/$site"
    touch "$out/$name/$site/.complete"
  fi
}

site_jobs() {  # site_jobs <site>: this server's jobs of the site: baselines (longest first), ver1's arms, TAIL baselines
  local site=$1 j v arm
  for j in "${WEB_JOBS[@]}"; do
    [[ ${j%%:*} == "$site" && " ${TAIL[*]} " != *" ${j#*:} "* ]] && echo "base:${j#*:}"
  done
  if [[ " ${WEB_SITES[*]:-} " == *" $site "* ]]; then
    for v in "${VARIANTS[@]}"; do for arm in fewshot ens context ens1; do echo "$v:$arm"; done; done
  fi
  for j in "${WEB_JOBS[@]}"; do
    [[ ${j%%:*} == "$site" && " ${TAIL[*]} " == *" ${j#*:} "* ]] && echo "base:${j#*:}"
  done
  return 0
}

phase_give() {  # hand unstarted TAIL baselines (or GIVE="site:baseline ...") over to r4090; prints TAKE="..."
  local j site m list=() given=()
  if [[ -n ${GIVE:-} ]]; then read -r -a list <<< "$GIVE"
  else for j in "${WEB_JOBS[@]}"; do [[ " ${TAIL[*]} " == *" ${j#*:} "* ]] && list+=("$j"); done; fi
  for j in "${list[@]}"; do
    site=${j%%:*}; m=${j#*:}
    [[ " ${WEB_JOBS[*]:-} " == *" $j "* ]] || { say "give: $j is not a job of $SERVER"; continue; }
    if [[ -d "$LOGS/$GIVEN_DIR/$site/base_$m" ]]; then given+=("$j"); say "give: $j was handed over before"; continue; fi
    if compgen -G "$WEB_BASE/$m/$site/*" > /dev/null; then say "give: $j has started here (kept)"; continue; fi
    mkdir -p "$LOGS/$CLAIMS_DIR/$site"
    if mkdir "$LOGS/$CLAIMS_DIR/$site/base_$m" 2> /dev/null; then  # the same atomic claim the container sets use
      mkdir -p "$LOGS/$GIVEN_DIR/$site/base_$m"; given+=("$j"); say "give: $j handed over"
    else say "give: $j has started here (kept)"; fi
  done
  say "TAKE=\"${given[*]:-}\""
}

web_set_worker() {  # web_set_worker <site> <site index> <set index>: this set takes the site's next unclaimed job
  local site=$1 set=${SETS[$3]} p job kind waiting claim jobs
  p=$(wa_port $(($2 + $3)))
  mapfile -t jobs < <(site_jobs "$site")
  while :; do
    waiting=0; claim=
    for job in "${jobs[@]}"; do
      job_done "$job" "$site" && continue
      [[ -d "$LOGS/$GIVEN_DIR/$site/${job/:/_}" ]] && continue  # handed over to r4090 (phase give)
      [[ -d "$LOGS/$CLAIMS_DIR/$site/${job/:/_}" ]] && continue
      kind=${job%%:*}
      if [[ $kind != base ]] && ! boost_complete "$kind" "$site"; then waiting=1; continue; fi  # arms need the boosting
      mkdir "$LOGS/$CLAIMS_DIR/$site/${job/:/_}" 2> /dev/null || continue  # another set took it
      claim=$job
      break
    done
    if [[ -z $claim ]]; then
      (( waiting )) || return 0
      [[ -f "$LOGS/web_boost.failed" ]] && { say "web $site set $set: boosting failed, ver1's arms not run"; return 1; }
      sleep "${POLL_SECONDS:-60}"
      continue
    fi
    if [[ $SKIP_RESTORE != 1 ]]; then
      say "restore $site set $set before $claim"
      "$PYW" "$RESTORE" "$site" --set "$set" --execute > "$LOGS/restore_${site}_${set}.log" 2>&1 \
        || { say "FAILED restore $site set $set (see $LOGS/restore_${site}_${set}.log)"; return 1; }
    fi
    say "start web $claim $site set $set :$p"
    if web_job "$claim" "$site" "$set" "$p" >> "$LOGS/web_${claim/:/_}_${site}.log" 2>&1; then say "done  web $claim $site"
    else say "FAILED web $claim $site (see $LOGS/web_${claim/:/_}_${site}.log)"; return 1; fi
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
  (( ${#WEB_ALL[@]} )) || return 0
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
  local out=runs/v1_4s_smoke_offline f
  for f in tests/test_*.py; do
    CUDA_VISIBLE_DEVICES= "$PY" "$f" > "$LOGS/smoke_offline_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED"; return 1; }
  done
  say "unit tests ok"
  bash -n scripts/run_v1_4s.sh && bash -n scripts/serve_vllm.sh && say "script syntax ok"
  rm -rf "$out"
  CUDA_VISIBLE_DEVICES= "$PY" tests/smoke_baselines_offline.py alfworld "$out/alf" > "$LOGS/smoke_offline_alf.log" 2>&1 \
    || { say "offline ALFWorld baselines FAILED (see $LOGS/smoke_offline_alf.log)"; return 1; }
  CUDA_VISIBLE_DEVICES= "$PYW" tests/smoke_baselines_offline.py webarena "$out/web" > "$LOGS/smoke_offline_web.log" 2>&1 \
    || { say "offline WebArena baselines FAILED (see $LOGS/smoke_offline_web.log)"; return 1; }
  grep -E "^(alfworld|webarena) |jitrl:" "$LOGS/smoke_offline_alf.log" "$LOGS/smoke_offline_web.log" | sed 's/^[^:]*://' || true
  say "smoke_offline done (fake LLM; outputs in $out)"
}

phase_smoke() {  # against this server's vLLM; outputs in runs/v1_4s_smoke, separate from the real run
  local out=runs/v1_4s_smoke m
  phase_smoke_offline || return 1
  if (( ${#ALF_GROUPS[@]} )); then
    local g=${ALF_GROUPS[0]}
    bg smoke_alf_boost "${ALF_ENV[@]}" "$PY" ver1/boost.py --env alfworld --demos "$ALF_DEMOS" --K "$K" --T 1 --N 2 \
       --groups "$g" --port "$(alf_port 0)" --out "$out/alf"
    for m in "${BASELINES[@]}"; do
      bg "smoke_alf_base_$m" "${ALF_ENV[@]}" "$PY" -m baselines.run --env alfworld --method "$m" --group "$g" \
         --demos "$ALF_DEMOS" --K "$K" --limit 1 --port "$(alf_port 1)" --out "$out/alf_base"
    done
    join || return 1
    bg smoke_alf_eval "${ALF_ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$out/alf" --demos "$ALF_DEMOS" \
       --arm ens --limit 1 --port "$(alf_port 0)" --out "$out/alf/eval"
    join || return 1
  fi
  if (( ${#WEB_SITES[@]} )); then
    "$PYW" - "${SETS[0]}" > "$LOGS/smoke_web_imports.log" 2>&1 <<'PYEOF' || { say "WebArena imports BROKEN (see $LOGS/smoke_web_imports.log)"; return 1; }
import sys
sys.path.insert(0, '.'); import baselines.run  # noqa: F401  (imports ver1/v1common after the boost package)
from boost.envs import webarena as W
W.setup(8000, sys.argv[1])
import common, evaluate, site_restore  # noqa: E401,F401
assert hasattr(common, 'load_env') and hasattr(evaluate, 'TaskEvaluator'), (common.__file__, evaluate.__file__)
PYEOF
    say "WebArena imports ok"
    if [[ -f $WEB_DEMOS ]]; then  # one read-only task on the last set, after a restore of that site
      local site=${WEB_SITES[0]} last=${SETS[${#SETS[@]}-1]}
      [[ $SKIP_RESTORE == 1 ]] || "$PYW" "$RESTORE" "$site" --set "$last" --execute > "$LOGS/smoke_restore.log" 2>&1 \
        || { say "smoke restore FAILED (see $LOGS/smoke_restore.log)"; return 1; }
      bg smoke_web_base "${WA_ENV[@]}" "$PYW" -m baselines.run --env webarena --method react --group "$site" \
         --site_set "$last" --demos "$WEB_DEMOS" --K "$K" --limit 1 --port "$(wa_port 0)" --out "$out/web_base"
      join || return 1
    else
      say "skip WebArena task smoke: $WEB_DEMOS not pulled yet"
    fi
  fi
  "$PY" - "$out" <<'PYEOF'
import glob, json, sys
out = sys.argv[1]
for f in sorted(glob.glob(f'{out}/**/*.json', recursive=True)):
    d = json.load(open(f))
    if 'group' in d and 'stage0' in d:
        fin = d.get('final') or {}
        print(f"ALFWorld boost: {d['group']} status={d['status']} feedbacks={len(d['feedbacks'])} "
              f"loss {d['stage0']['mean_step_loss']:.3f} -> {fin.get('mean_step_loss', float('nan')):.3f}")
    elif 'steps' in d and 'success' in d:
        n = max(1, len(d['steps']))
        print(f"{d.get('method', d.get('arm'))} {d['env']}: task {d.get('index', d.get('task_id'))} success={d['success']} "
              f"steps={len(d['steps'])} {d['elapsed_seconds'] / n:.1f} s/step")
PYEOF
  say "smoke done (outputs in $out)"
}

phase_status() {
  "$PY" - "$RUNS" "$K" "$ABLATION" "${ALF_GROUPS[*]:-}" "${WEB_SITES[*]:-}" "${BASELINES[*]}" "${ALF_BASE_GROUPS[*]:-}" "${WEB_JOBS[*]:-}" <<'PYEOF'
import collections, glob, json, os, sys
runs, K, abl = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
alf_groups, web_sites, bases, alf_base = sys.argv[4].split(), sys.argv[5].split(), sys.argv[6].split(), sys.argv[7].split()
web_jobs = [j.split(':') for j in sys.argv[8].split()]  # (site, baseline) run on this server
variants = [('main', '')] + ([('nofs', '_nofs')] if abl else [])
plan = json.load(open('data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen_all']
n_alf = collections.Counter(t['room_type'] for t in plan)
lite = collections.Counter(r['site'] for r in json.load(open('data/webarena_lite_129.json'))['splits']['lite'])
def boosted(d, groups):
    out = []
    for g in groups:
        f = f'{d}/{g}.json'
        out.append(f"{g}:{json.load(open(f))['status'] if os.path.exists(f) else '-'}")
    return ' '.join(out)
if web_sites:
    pool = json.load(open('data/webarena_demos.json'))['groups'] if os.path.exists('data/webarena_demos.json') else {}
    print('web demos ' + ' '.join(f'{s} {len(pool.get(s, []))}' for s in web_sites))
tot_alf = sum(n_alf[g] for g in alf_groups)
for v, suf in variants:
    a, w = f'{runs}/alf_K{K}{suf}', f'{runs}/web_K{K}{suf}'
    if alf_groups:
        print(f'[{v}] alf boost  {boosted(a, alf_groups)}')
    if web_sites:
        print(f'[{v}] web boost  {boosted(w, web_sites)}')
    for arm in ('fewshot', 'context', 'ens1', 'ens'):
        cells = []
        if alf_groups:
            cells.append(f"alf {len(glob.glob(f'{a}/eval/{arm}/task_*.json'))}/{tot_alf}")
        if web_sites:
            cells.append('web ' + ' '.join(f"{s} {len(glob.glob(f'{w}/eval/{arm}/{s}/task_*.json'))}/{lite[s]}" for s in web_sites))
        print(f'[{v}] {arm:8s} ' + '   '.join(cells))
for m in bases:
    cells = []
    if alf_base:
        cells.append('alf ' + ' '.join(f"{g} {len(glob.glob(f'{runs}/alf_base_K{K}/{m}/{g}/task_*.json'))}/{n_alf[g]}"
                                       for g in alf_base))
    mine = [s for s, b in web_jobs if b == m]
    if mine:
        cells.append('web ' + ' '.join(f"{s} {len(glob.glob(f'{runs}/web_base_K{K}/{m}/{s}/task_*.json'))}/{lite[s]}" for s in mine))
    if cells:
        print(f'[base] {m:13s} ' + '   '.join(cells))
PYEOF
}

phase_summary() {
  local v d
  for v in "${VARIANTS[@]}"; do
    for d in "$RUNS/alf_K${K}$(suffix $v)" "$RUNS/web_K${K}$(suffix $v)"; do
      [[ -d $d ]] || continue
      echo "== $d"; "$PY" analysis/summarize.py boost "$d" || true
      [[ -d $d/eval ]] && { "$PY" analysis/summarize.py ver1 "$d/eval" || true; }
    done
  done
  for d in "$ALF_BASE" "$WEB_BASE"; do
    [[ -d $d ]] && { echo "== $d (baselines)"; "$PY" analysis/summarize.py ver1 "$d" || true; }
  done
}

phase_all() {
  phase_check || return 1
  ( phase_alf ) & local a=$!
  ( phase_web ) & local w=$!
  local fail=0
  wait $a || { say "ALFWorld pipeline FAILED"; fail=1; }
  wait $w || { say "WebArena pipeline FAILED"; fail=1; }
  [[ $fail == 0 ]] && say "COMPLETE $SERVER" || return 1
}

for ph in "${PHASES[@]}"; do
  declare -F "phase_$ph" > /dev/null || { echo "unknown phase: $ph" >&2; exit 1; }
  say "=== $SERVER phase $ph (git $(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo ', uncommitted changes'))"
  "phase_$ph"
done
