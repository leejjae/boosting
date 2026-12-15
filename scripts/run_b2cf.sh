#!/usr/bin/env bash
# CROSS-FITTED boosting (ver1/boost_cf.py), in ReAct form on sampled thoughts: configs cf3g and cf1g, run together.
# Per round, candidate j is written from the WHOLE demonstrations other than D_j (each expert action marked with the
# model's probability and its preferred action) and its coefficient is fit on D_j only, in [0, min(c, 1 - sum alpha)];
# among the candidates with alpha > 0 and a loss reduction of at least 1e-3 per step of D_j (--min_gain: below it alpha
# is not identified by D_j), the largest reduction per step is adopted; the run stops at the first round with none. Every
# distribution during boosting is the mean over 8 thoughts sampled at T = 0.7 (as fix1ts); the evaluated policy writes
# ONE T = 0 thought per prompt, exactly as before, so no baseline changes and the `fewshot` arm of the b2ts run on the
# SAME server is reused (FEWSHOT=reuse; the code it ran is unchanged since 948bad1). ALFWorld (Qwen3-8B, valid_unseen
# 134) and WebArena-Lite (Qwen3-32B-AWQ, 129) on four servers, N = 3 demonstrations (D = pool[:3]), at most 10 rounds,
# one attempt per task. GUIDE_b2cf.md is the runbook.
#
# Configs (ver1/boost_cf.py flags; both --alpha_sum_cap 1 --min_gain 1e-3 --sampled_policy --thought_samples 8):
#   cf3g  --clip 1/3   the clip fixed before any result
#   cf1g  --clip 1     cross-fitting alone: only the sum cap bounds a coefficient (the ablation of the clip)
#   (cf3, the first run on s5090: clip 1/3 without --min_gain; it adopted a note whose alpha was set by noise. cf3g
#    takes the cf3 group files that the --min_gain rule leaves unchanged; see GUIDE_b2cf.md)
#
#   server  STAGE          vLLM (scripts/serve_vllm.sh)                work
#   s5090   alf (default)  alf2: 8B :8004 :8006                        ALFWorld, 4 rooms, 134 tasks
#   a3090   web            wa_pairs: 32B tp2 :8000 :8002, sets a b     WebArena shopping (45)
#   b3090   web            wa_pairs: 32B tp2 :8000 :8002, sets a b     WebArena shopping_admin (35) and reddit (19)
#   r4090   web            wa_tp: 32B tp2 :8000, sets a b              WebArena gitlab (30)
#
# The site of each server is the one it had in the b2ts run, so its b2ts `fewshot` result is on the same server.
# ALFWorld: the (config, room) boostings spread over the vLLM servers, then one worker per vLLM server takes the next
# unclaimed job of the queue (per config: ens in two halves, held-out; fewshot only when it is not reused).
# WebArena: per (site, config), boosting (the class set of a demonstration step: the policy's own action, 5 samples, the
# expert action, and every sampled thought's action), then a free container set takes the site's next unclaimed
# (config, arm) and
# restores the site before it (no backup container is kept); one job = one arm on all tasks of one site, in order on
# one set. The held-out report runs beside the arms. Finished work is skipped (group files with status 'complete', task
# files, .complete markers), so the same command resumes a stopped run.
#
# usage: [STAGE=alf|web] scripts/run_b2cf.sh <s5090|a3090|b3090|r4090> [phase ...]   (default: all)
#   smoke_offline  unit tests, script syntax, the whole path on a fake LLM (no GPU)
#   serve          start this stage's vLLM if it is not up
#   check          models, bfloat16, KV cache, data hashes, venvs, an ALFWorld game / site URLs and the restore
#                  connection, disk, the b2ts fewshot results to reuse (changes nothing)
#   smoke          live: ONE round of boosting on one group (3 cross-fitted candidates, thought sampling) and one
#                  fewshot task (runs/b2cf_smoke; WebArena: after a restore on the last set)
#   all            check, then this stage's work
#   status         progress of this stage's jobs
#   summary        boosting, held-out and success tables (analysis/b2_report.py)
#   export         compact results for git: data/b2cf_boost/, docs/results/b2cf_<server>.json
# env: RUNS=runs/b2cf  CFGS="cf3g cf1g"  SHARDS (ALFWorld; s5090 8, others 6)  SITES="<site> ..." (WebArena, instead of the server's)
#      FEWSHOT=reuse|run (reuse: copy the b2ts fewshot result of this server, run it when there is none)
#      FEWSHOT_FROM=runs/b2ts  SKIP_RESTORE=0  MIN_FREE_GB=50
set -euo pipefail
SERVER=${1:?usage: scripts/run_b2cf.sh s5090|a3090|b3090|r4090 [phase ...]}
shift
PHASES=("${@:-all}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYW=${PYW:-/workspace/venvs/webarena/bin/python}
export JITRL_RELEASE=${JITRL_RELEASE:-$ROOT/third_party/jitrl}
export WA_HOST_ADDR=${WA_HOST_ADDR:-172.17.0.1}
RUNS=${RUNS:-runs/b2cf}
FEWSHOT=${FEWSHOT:-reuse}
FEWSHOT_FROM=${FEWSHOT_FROM:-runs/b2ts}
FEWSHOT_CFG=fix1ts
N_DEMOS=3; ROUNDS=10
SKIP_RESTORE=${SKIP_RESTORE:-0}
MIN_FREE_GB=${MIN_FREE_GB:-50}
MIN_KV=32768
ALF_MODEL=${ALF_MODEL:-qwen3-8b}
WA_MODEL=${WA_MODEL:-qwen3-32b}
ALF_DEMOS=data/alfworld_room_demos.json  # groups = room types, D = pool[:3], held-out = pool[3:13]
WEB_DEMOS=data/webarena_demos.json       # groups = sites, same split
RESTORE=$JITRL_RELEASE/experiments/webarena_sd/site_restore.py   # check only (plan); the run restores with ver1/rollouts.py
ROOMS=(kitchen living_room bedroom bathroom)
read -r -a CFGS <<< "${CFGS:-cf3g cf1g}"
cfg_flags() {  # cfg_flags <config>: the ver1/boost_cf.py flags of a config
  case $1 in
    cf3g) echo --clip 0.3333333333333333 --alpha_sum_cap 1 --min_gain 1e-3 --sampled_policy --thought_samples 8 ;;
    cf1g) echo --clip 1 --alpha_sum_cap 1 --min_gain 1e-3 --sampled_policy --thought_samples 8 ;;
    cf3)  echo --clip 0.3333333333333333 --alpha_sum_cap 1 --min_gain 0 --sampled_policy --thought_samples 8 ;;
    *) return 1 ;;
  esac
}
for c in "${CFGS[@]}"; do cfg_flags "$c" > /dev/null || { echo "unknown config: $c (cf3g | cf1g | cf3)" >&2; exit 1; }; done
QUEUE=()   # ALFWorld, the longest first: the ens halves of every config, the held-out reports, fewshot (done when reused)
for c in "${CFGS[@]}"; do QUEUE+=("$c:eval:ens@0" "$c:eval:ens@1"); done
for c in "${CFGS[@]}"; do QUEUE+=("$c:heldout"); done
for c in "${CFGS[@]}"; do QUEUE+=("$c:eval:fewshot"); done
WEB_JOBS=()   # queue order within a site: config:arm (fewshot: done when reused)
for c in "${CFGS[@]}"; do WEB_JOBS+=("$c:ens"); done
for c in "${CFGS[@]}"; do WEB_JOBS+=("$c:fewshot"); done

PORTS=(); WA_PORTS=(); SETS=(); WEB_SITES=()
case "$SERVER" in
  s5090) STAGE=${STAGE:-alf}; ALF_SERVE=alf2; ALF_ALL=(8004 8006); SHARDS=${SHARDS:-8}
         WA_SERVE=wa2; WA_ALL=(8000 8002); SETS_ALL=(a b c); SITES_DEFAULT="gitlab" ;;   # web: only with SITES=...
  a3090) STAGE=${STAGE:-web}; ALF_SERVE=alf4; ALF_ALL=(8004 8006 8012 8014)
         WA_SERVE=wa_pairs; WA_ALL=(8000 8002); SETS_ALL=(a b); SITES_DEFAULT="shopping" ;;
  b3090) STAGE=${STAGE:-web}; ALF_SERVE=alf4; ALF_ALL=(8004 8006 8012 8014)
         WA_SERVE=wa_pairs; WA_ALL=(8000 8002); SETS_ALL=(a b); SITES_DEFAULT="shopping_admin reddit" ;;
  r4090) STAGE=${STAGE:-web}; ALF_SERVE=alf2; ALF_ALL=(8004 8006)
         WA_SERVE=wa_tp; WA_ALL=(8000); SETS_ALL=(a b); SITES_DEFAULT="gitlab" ;;
  *) echo "unknown server: $SERVER (s5090 | a3090 | b3090 | r4090)" >&2; exit 1 ;;
esac
SHARDS=${SHARDS:-6}
case "$STAGE" in
  alf) PORTS=("${ALF_ALL[@]}"); SERVE=$ALF_SERVE ;;
  web) WA_PORTS=("${WA_ALL[@]}"); SERVE=$WA_SERVE; SETS=("${SETS_ALL[@]}"); read -r -a WEB_SITES <<< "${SITES:-$SITES_DEFAULT}" ;;
  *) echo "STAGE=alf | web" >&2; exit 1 ;;
esac
uses_alf() { [[ $STAGE == alf ]]; }
uses_web() { [[ $STAGE == web ]]; }
[[ $FEWSHOT == reuse || $FEWSHOT == run ]] || { echo "FEWSHOT=reuse | run" >&2; exit 1; }

LOGS=${LOGS:-logs/b2cf/$SERVER}
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }
ENV=(env "BOOST_MODEL=$ALF_MODEL")
WA_ENV=(env "BOOST_MODEL=$WA_MODEL")
served_model() { curl -sf -m 5 "localhost:$1/v1/models" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true; }
wa_port() { echo "${WA_PORTS[$(( $1 % ${#WA_PORTS[@]} ))]}"; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
complete() {  # complete <group file>: 0 when it is a finished cross-fitted run in ReAct form
  "$PY" -c "import json,sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r.get('status') == 'complete' and r.get('policy') == 'think' and r.get('variant') == 'crossfit' else 1)" "$1" 2>/dev/null
}
n_tasks() { find "$1" -maxdepth 1 -name 'task_*.json' 2>/dev/null | wc -l; }
lite_count() { "$PY" -c "import json,sys; print(sum(r['site'] == sys.argv[1] for r in json.load(open('data/webarena_lite_129.json'))['splits']['lite']))" "$1"; }
reuse_fewshot() {  # reuse_fewshot <from dir> <to dir> <tasks wanted>: copy a complete b2ts fewshot result; 1 when there is none
  local from=$1 to=$2 want=$3 n
  [[ $FEWSHOT == reuse ]] || return 1
  [[ -f $to/.complete ]] && return 0
  [[ -f $from/.complete ]] || return 1
  n=$(n_tasks "$from")
  [[ $n == "$want" ]] || { say "fewshot in $from has $n task files, not $want: it is run again"; return 1; }
  mkdir -p "$to"
  cp "$from"/task_*.json "$to"/
  echo "copied from $from ($(git rev-parse --short HEAD 2>/dev/null), $(date '+%F %T'))" > "$to/REUSED_FROM"
  touch "$to/.complete"
  say "fewshot reused: $from -> $to ($n tasks)"
}

# ---- ALFWorld (Qwen3-8B) ----------------------------------------------------------------------------------------------
ALF=$RUNS/alf
alf_boost() { echo "$ALF/boost/$1"; }   # alf_boost <config>
boosting() {  # the (config, room) runs spread over the vLLM servers
  local c g n=0 pids=() names=() fail=0 i flags
  for c in "${CFGS[@]}"; do
    read -r -a flags <<< "$(cfg_flags "$c")"
    for g in "${ROOMS[@]}"; do
      n=$((n + 1))
      complete "$(alf_boost "$c")/$g.json" && continue
      "${ENV[@]}" "$PY" ver1/boost_cf.py --env alfworld --demos "$ALF_DEMOS" --n_demos "$N_DEMOS" --rounds "$ROUNDS" \
        --groups "$g" --policy think --port "${PORTS[$(( (n - 1) % ${#PORTS[@]} ))]}" --out "$(alf_boost "$c")" "${flags[@]}" \
        > "$LOGS/boost_${c}_$g.log" 2>&1 &
      pids+=($!); names+=("$c/$g")
    done
  done
  (( ${#pids[@]} )) && say "start boosting: ${names[*]}"
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then say "done  boost ${names[$i]}"; else say "FAILED boost ${names[$i]} (see $LOGS/boost_${names[$i]/\//_}.log)"; fail=1; fi
  done
  return $fail
}
job_done() {  # job_done <config:kind[:arm]>
  local c kind arm half=
  IFS=: read -r c kind arm <<< "$1"
  if [[ $kind == heldout ]]; then [[ -f $ALF/heldout/$c/stage1.json ]]; return; fi
  [[ $arm == *@* ]] && { half=_${arm#*@}; arm=${arm%@*}; }
  [[ -f $ALF/eval/$c/$arm/.complete$half ]]
}
job() {  # job <config:kind[:arm]> <port>
  local c kind arm half= s n pids=() fail=0 out
  IFS=: read -r c kind arm <<< "$1"
  if [[ $kind == heldout ]]; then
    "${ENV[@]}" "$PY" ver1/stage1.py --env alfworld --boost "$(alf_boost "$c")" --demos "$ALF_DEMOS" --val_from "$N_DEMOS" --n_val 10 \
      --policy think --port "$2" --out "$ALF/heldout/$c" > "$LOGS/heldout_$c.log" 2>&1
    return
  fi
  [[ $arm == *@* ]] && { half=${arm#*@}; arm=${arm%@*}; }
  for s in $(seq 0 $((SHARDS - 1))); do
    if [[ -n $half ]]; then n="$((2 * s + half))/$((2 * SHARDS))"; else n="$s/$SHARDS"; fi
    "${ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$(alf_boost "$c")" --demos "$ALF_DEMOS" --arm "$arm" \
      --eval_demos all --policy think --port "$2" --shard "$n" --out "$ALF/eval/$c" \
      > "$LOGS/eval_${c}_${arm}${half:+_h$half}_$s.log" 2>&1 &
    pids+=($!)
  done
  for s in "${pids[@]}"; do wait "$s" || fail=1; done
  [[ $fail == 0 ]] || return 1
  out=$ALF/eval/$c/$arm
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
    say "start $claim :$port"
    if job "$claim" "$port"; then say "done  $claim"; else say "FAILED $claim (see $LOGS/)"; fi
  done
}
phase_alf() {  # one invocation per server at a time: the claims of an earlier invocation are dropped
  local i pids=() j fail=0 c
  for c in "${CFGS[@]}"; do
    reuse_fewshot "$FEWSHOT_FROM/alf/eval/$FEWSHOT_CFG/fewshot" "$ALF/eval/$c/fewshot" 134 || say "fewshot $c not reused: it is run here"
  done
  boosting || { say "a boosting FAILED: the held-out reports and the arms are not run"; return 1; }
  rm -rf "$CLAIMS"; mkdir -p "$CLAIMS"
  for i in "${!PORTS[@]}"; do worker "$i" & pids+=($!); sleep 2; done
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  for j in "${QUEUE[@]}"; do job_done "$j" || { say "NOT DONE $j"; fail=1; }; done
  return $fail
}

# ---- WebArena (Qwen3-32B-AWQ) ----------------------------------------------------------------------------------------
WEB=$RUNS/web
web_work() { echo "$WEB/boost_work/$1"; }   # web_work <config>: boosting work folder (cache, log)
web_pub() { echo "$WEB/boost/$1"; }         # web_pub <config>: a site's group file is copied here when complete; the arms read it
site_url() {
  local base off
  case $1 in shopping) base=7770 ;; shopping_admin) base=7780 ;; gitlab) base=8023 ;; reddit) base=9999 ;; esac
  case $2 in a) off=0 ;; b) off=10000 ;; c) off=20000 ;; esac
  echo "http://$WA_HOST_ADDR:$((base + off))/"
}
web_restore() {  # web_restore <site> <set> <port> <log>: from the baseline image; the replaced container is dropped
  local before; before=$(free_gb)
  "$PYW" ver1/rollouts.py restore --site "$1" --site_set "$2" --port "$3" > "$4" 2>&1 || return 1
  say "restored $1 set $2 (disk free on /: $before GB -> $(free_gb) GB)"
}
web_boost_one() {  # web_boost_one <config> <site> <port>
  local flags; read -r -a flags <<< "$(cfg_flags "$1")"
  "${WA_ENV[@]}" "$PYW" ver1/boost_cf.py --env webarena --demos "$WEB_DEMOS" --n_demos "$N_DEMOS" --rounds "$ROUNDS" \
    --groups "$2" --policy think --port "$3" --out "$(web_work "$1")" "${flags[@]}" > "$LOGS/boost_${1}_$2.log" 2>&1 || return 1
  mkdir -p "$(web_pub "$1")"
  cp "$(web_work "$1")/$2.json" "$(web_pub "$1")/.$2.json.tmp" && mv "$(web_pub "$1")/.$2.json.tmp" "$(web_pub "$1")/$2.json"
}
web_heldout() {  # web_heldout <config>: the sites of this server whose group file is in its web_pub folder
  [[ -f $WEB/heldout/$1/stage1.json ]] && return 0
  say "start heldout web $1"
  if "${WA_ENV[@]}" "$PYW" ver1/stage1.py --env webarena --boost "$(web_pub "$1")" --demos "$WEB_DEMOS" --val_from "$N_DEMOS" --n_val 10 \
       --policy think --port "$(wa_port 1)" --out "$WEB/heldout/$1" > "$LOGS/heldout_web_$1.log" 2>&1; then say "done  heldout web $1"
  else say "FAILED heldout web $1 (a report only; see $LOGS/heldout_web_$1.log)"; return 1; fi
}
web_boosting() {  # then the held-out reports (each needs every site of this server; the arms do not wait for them)
  local i=0 pids=() fail=0 site c
  rm -f "$LOGS/web_boost.failed"
  for site in "${WEB_SITES[@]}"; do for c in "${CFGS[@]}"; do
    if complete "$(web_pub "$c")/$site.json"; then say "boosting of $c $site is done already"; continue; fi
    say "start boost $c $site :$(wa_port "$i")"
    ( web_boost_one "$c" "$site" "$(wa_port "$i")" && say "done  boost $c $site" || { say "FAILED boost $c $site (see $LOGS/boost_${c}_$site.log)"; exit 1; } ) &
    pids+=($!); i=$((i + 1))
  done; done
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  [[ $fail == 0 ]] || { touch "$LOGS/web_boost.failed"; return 1; }
  for c in "${CFGS[@]}"; do web_heldout "$c" || fail=1; done
  return $fail
}
web_job_dir() { echo "$WEB/eval/$1/$2/$3"; }   # web_job_dir <config> <arm> <site>
WEB_CLAIMS=$LOGS/web_claims
web_set_worker() {  # web_set_worker <site index> <set index>: this set takes the site's next unclaimed config:arm
  local site=${WEB_SITES[$1]} set=${SETS[$2]} p j c arm claim waiting
  p=$(wa_port $(($1 + $2)))
  while :; do
    waiting=0; claim=
    for j in "${WEB_JOBS[@]}"; do
      IFS=: read -r c arm <<< "$j"
      [[ -f $(web_job_dir "$c" "$arm" "$site")/.complete ]] && continue
      [[ -d $WEB_CLAIMS/$site/$c.$arm ]] && continue
      if ! complete "$(web_pub "$c")/$site.json"; then waiting=1; continue; fi   # every arm reads the site's group file
      mkdir "$WEB_CLAIMS/$site/$c.$arm" 2>/dev/null || continue                 # another set took it
      claim=$j; break
    done
    if [[ -z $claim ]]; then
      (( waiting )) || return 0
      [[ -f $LOGS/web_boost.failed ]] && { say "web $site set $set: boosting failed, its arms are not run"; return 1; }
      sleep "${POLL_SECONDS:-60}"; continue
    fi
    IFS=: read -r c arm <<< "$claim"
    if [[ $SKIP_RESTORE != 1 ]]; then
      say "restore $site set $set before $c $arm"
      web_restore "$site" "$set" "$p" "$LOGS/restore_${site}_${set}.log" \
        || { say "FAILED restore $site set $set (see $LOGS/restore_${site}_${set}.log)"; return 1; }
    fi
    say "start web $c $arm $site set $set :$p"
    if "${WA_ENV[@]}" "$PYW" ver1/evaluate.py --env webarena --boost "$(web_pub "$c")" --demos "$WEB_DEMOS" --arm "$arm" --policy think \
         --site "$site" --site_set "$set" --port "$p" --out "$WEB/eval/$c" >> "$LOGS/web_${c}_${arm}_${site}.log" 2>&1; then
      mkdir -p "$(web_job_dir "$c" "$arm" "$site")"; touch "$(web_job_dir "$c" "$arm" "$site")/.complete"
      say "done  web $c $arm $site"
    else say "FAILED web $c $arm $site (see $LOGS/web_${c}_${arm}_${site}.log)"; return 1; fi
  done
}
phase_web() {  # one invocation per server at a time: the claims of an earlier invocation are dropped
  local s i pids=() fail=0 b j c arm
  rm -rf "${WEB_CLAIMS:?}"
  for s in "${WEB_SITES[@]}"; do for c in "${CFGS[@]}"; do
    reuse_fewshot "$FEWSHOT_FROM/web/eval/$FEWSHOT_CFG/fewshot/$s" "$(web_job_dir "$c" fewshot "$s")" "$(lite_count "$s")" \
      || say "fewshot $c $s not reused: it is run here"
  done; done
  ( web_boosting ) & b=$!
  for s in "${!WEB_SITES[@]}"; do
    mkdir -p "$WEB_CLAIMS/${WEB_SITES[$s]}"
    for i in "${!SETS[@]}"; do ( web_set_worker "$s" "$i" ) & pids+=($!); done
  done
  wait $b || { say "WebArena boosting or held-out FAILED"; fail=1; }
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  for s in "${WEB_SITES[@]}"; do for j in "${WEB_JOBS[@]}"; do
    IFS=: read -r c arm <<< "$j"
    [[ -f $(web_job_dir "$c" "$arm" "$s")/.complete ]] || { say "NOT DONE web $c $arm $s"; fail=1; }
  done; done
  return $fail
}

phase_from_cf3() {  # s5090 only, once, before `all`: cf3g takes each cf3 room whose every round the --min_gain rule leaves unchanged
  [[ -d $ALF/boost/cf3 ]] || { say "no $ALF/boost/cf3: nothing to take"; return 0; }
  [[ -f $ALF/eval/cf3/ens/.complete ]] || { say "cf3 ens is not complete: wait for it"; return 1; }
  "$PY" - "$ALF" <<'PYEOF'
import glob, json, os, shutil, sys
sys.path.insert(0, 'ver1')
from boost_cf import choose
alf, gain = sys.argv[1], 1e-3
src, dst = f'{alf}/boost/cf3', f'{alf}/boost/cf3g'
os.makedirs(dst, exist_ok=True)
kept = []
for f in sorted(glob.glob(f'{src}/*.json')):
    r = json.load(open(f))
    if r.get('status') != 'complete' or r.get('variant') != 'crossfit':
        continue
    old = [next((i for i, c in enumerate(x['candidates']) if c['chosen']), None) for x in r['rounds']]
    new = [choose(x['candidates'], gain) for x in r['rounds']]
    if old != new:
        print(f"{r['group']}: the rule changes round {next(k for k, (a, b) in enumerate(zip(old, new), 1) if a != b)}: run again")
        continue
    r['params']['min_gain'] = gain
    for x in r['rounds']:
        for c in x['candidates']:
            if c['alpha'] > 0:
                c['below_min_gain'] = c['reduction_per_step'] < gain
    r['derived_from'] = dict(run=src, why='every adopted candidate of cf3 is eligible under --min_gain 1e-3 and every '
                             'round keeps its choice: a cf3g run on the same LLM outputs gives this record')
    json.dump(r, open(f'{dst}/{os.path.basename(f)}', 'w'), indent=1)
    kept.append(r['group'])
    print(f"{r['group']}: unchanged under the rule, taken")
if not os.path.exists(f'{dst}/cache.sqlite'):
    shutil.copyfile(f'{src}/cache.sqlite', f'{dst}/cache.sqlite')   # base forwards and sampled thoughts: same prompts
e_src, e_dst = f'{alf}/eval/cf3/ens', f'{alf}/eval/cf3g/ens'
os.makedirs(e_dst, exist_ok=True)
n = 0
for f in sorted(glob.glob(f'{e_src}/task_*.json')):
    if json.load(open(f))['group'] in kept and not os.path.exists(f'{e_dst}/{os.path.basename(f)}'):
        shutil.copyfile(f, f'{e_dst}/{os.path.basename(f)}'); n += 1
open(f'{e_dst}/TAKEN_FROM', 'w').write(f'task files of the rooms {kept} copied from {e_src}\n')
print(f'ens task files of {kept} copied: {n}')
for c in ('cf1g',):   # the same base forwards and round-1 thought samples
    os.makedirs(f'{alf}/boost/{c}', exist_ok=True)
    if not os.path.exists(f'{alf}/boost/{c}/cache.sqlite'):
        shutil.copyfile(f'{src}/cache.sqlite', f'{alf}/boost/{c}/cache.sqlite')
PYEOF
  say "from_cf3 done"
}

# ---- serve, check, smoke ---------------------------------------------------------------------------------------------
want_model() { uses_alf && echo "$ALF_MODEL" || echo "$WA_MODEL"; }
phase_serve() {
  local p t up=1 want; want=$(want_model)
  for p in "${PORTS[@]}" "${WA_PORTS[@]}"; do [[ $(served_model "$p") == "$want" ]] || up=0; done
  if [[ $up == 1 ]]; then say "vLLM already up on ${PORTS[*]:-} ${WA_PORTS[*]:-}"; return 0; fi
  for p in "${PORTS[@]}" "${WA_PORTS[@]}"; do
    [[ -z $(served_model "$p") ]] || { say "port $p serves '$(served_model "$p")': stop the servers of this stage first (by PID), then serve again"; return 1; }
  done
  TOPK=${TOPK:-20} scripts/serve_vllm.sh "$SERVE"
  for p in "${PORTS[@]}" "${WA_PORTS[@]}"; do
    for t in $(seq 1 180); do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null && break; sleep 10; done
    [[ -n $(served_model "$p") ]] || { say "vLLM :$p did not come up (see vllm_*.log)"; return 1; }
    say "vLLM :$p up ($(served_model "$p"))"
  done
}

phase_check() {
  local bad=0 p m f kv set site code free pat want; want=$(want_model)
  for p in "${PORTS[@]}" "${WA_PORTS[@]}"; do
    m=$(served_model "$p")
    [[ $m == "$want" ]] && say "ok   vLLM :$p $m" || { say "MISSING/WRONG vLLM :$p (serves '${m:-nothing}', need $want; phase serve)"; bad=1; }
  done
  uses_alf && pat='vllm_alf*.log' || pat='vllm_wa*.log'
  for f in $pat; do
    [[ -f $f ]] || continue
    if grep -q "dtype=torch.float16" "$f"; then say "BROKEN $f: float16 server; restart with scripts/serve_vllm.sh (bfloat16)"; bad=1
    elif grep -q "dtype=torch.bfloat16" "$f"; then say "ok   $f bfloat16"; fi
    uses_web || continue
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
SHAEOF
  then say "ok   data files (sha256)"
  else say "CHANGED or MISSING data files (see $LOGS/check_sha.log; git pull, do not regenerate)"; bad=1; fi
  if uses_alf; then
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
    free=$(free_gb)
    (( free >= MIN_FREE_GB )) && say "ok   disk: $free GB free on /" || { say "LOW disk: $free GB free on / (< $MIN_FREE_GB GB)"; bad=1; }
  fi
  if uses_alf; then
    f=$FEWSHOT_FROM/alf/eval/$FEWSHOT_CFG/fewshot
    if [[ -f $ALF/eval/${CFGS[0]}/fewshot/.complete ]]; then say "ok   fewshot alf already in place"
    elif [[ $FEWSHOT == reuse && -f $f/.complete && $(n_tasks "$f") == 134 ]]; then say "ok   fewshot alf to reuse: $f (134 tasks)"
    else say "note fewshot alf is run here (FEWSHOT=$FEWSHOT; $f: $(n_tasks "$f") task files)"; fi
  fi
  if uses_web; then
    for site in "${WEB_SITES[@]}"; do
      f=$FEWSHOT_FROM/web/eval/$FEWSHOT_CFG/fewshot/$site
      if [[ -f $(web_job_dir "${CFGS[0]}" fewshot "$site")/.complete ]]; then say "ok   fewshot $site already in place"
      elif [[ $FEWSHOT == reuse && -f $f/.complete && $(n_tasks "$f") == $(lite_count "$site") ]]; then say "ok   fewshot $site to reuse: $f ($(n_tasks "$f") tasks)"
      else say "note fewshot $site is run here (FEWSHOT=$FEWSHOT; $f: $(n_tasks "$f") task files)"; fi
    done
  fi
  for f in tests/test_core.py tests/test_think.py tests/test_boost2.py tests/test_boost_cf.py; do
    CUDA_VISIBLE_DEVICES= "$PY" "$f" > "$LOGS/check_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED (see $LOGS)"; bad=1; }
  done
  bash -n scripts/run_b2cf.sh || bad=1
  for c in "${CFGS[@]}"; do say "config $c: $(cfg_flags "$c")"; done
  [[ $bad == 0 ]] && say "check passed ($STAGE ${CFGS[*]})" || { say "check FAILED"; return 1; }
}

phase_smoke_offline() {  # no GPU (CUDA hidden), no vLLM, no site
  local f out=runs/b2cf_smoke_offline
  for f in tests/test_core.py tests/test_think.py tests/test_boost2.py tests/test_boost_cf.py; do
    CUDA_VISIBLE_DEVICES= "$PY" "$f" > "$LOGS/smoke_offline_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED (see $LOGS)"; return 1; }
  done
  bash -n scripts/run_b2cf.sh && bash -n scripts/serve_vllm.sh && say "unit tests and script syntax ok"
  rm -rf "$out"
  if uses_alf; then
    CUDA_VISIBLE_DEVICES= "$PY" tests/smoke_cf_offline.py alfworld "$out/alf" > "$LOGS/smoke_offline_alf.log" 2>&1 \
      || { say "offline ALFWorld path FAILED (see $LOGS/smoke_offline_alf.log)"; return 1; }
    grep -E "^alfworld boost_cf" "$LOGS/smoke_offline_alf.log" || true
  fi
  if uses_web; then
    CUDA_VISIBLE_DEVICES= "$PYW" tests/smoke_cf_offline.py webarena "$out/web" > "$LOGS/smoke_offline_web.log" 2>&1 \
      || { say "offline WebArena path FAILED (see $LOGS/smoke_offline_web.log)"; return 1; }
    grep -E "^webarena boost_cf" "$LOGS/smoke_offline_web.log" || true
  fi
  say "smoke_offline done (fake LLM; outputs in $out)"
}

phase_smoke() {  # live: one round of boosting (the last config of CFGS) on one group (3 cross-fitted candidates), then one fewshot task; outputs in runs/b2cf_smoke
  local out=runs/b2cf_smoke site last t0 flags c=${CFGS[${#CFGS[@]}-1]}
  read -r -a flags <<< "$(cfg_flags "$c")"
  rm -rf "$out"
  say "smoke with config $c: ${flags[*]}"
  t0=$(date +%s)
  if uses_alf; then
    "${ENV[@]}" "$PY" ver1/boost_cf.py --env alfworld --demos "$ALF_DEMOS" --n_demos "$N_DEMOS" --rounds 1 --groups living_room \
      --policy think --port "${PORTS[0]}" --out "$out/alf/boost" "${flags[@]}" > "$LOGS/smoke_boost.log" 2>&1 \
      || { say "smoke boost FAILED (see $LOGS/smoke_boost.log)"; return 1; }
    say "smoke boosting round 1 of living_room took $(( ($(date +%s) - t0) / 60 )) min"
    "${ENV[@]}" "$PY" ver1/evaluate.py --env alfworld --boost "$out/alf/boost" --demos "$ALF_DEMOS" --arm fewshot \
      --eval_demos all --policy think --port "${PORTS[${#PORTS[@]}-1]}" --limit 1 --out "$out/alf/eval" \
      > "$LOGS/smoke_eval.log" 2>&1 || { say "smoke eval FAILED (see $LOGS/smoke_eval.log)"; return 1; }
  fi
  if uses_web; then
    site=${WEB_SITES[0]}; last=${SETS[${#SETS[@]}-1]}
    "${WA_ENV[@]}" "$PYW" ver1/boost_cf.py --env webarena --demos "$WEB_DEMOS" --n_demos "$N_DEMOS" --rounds 1 --groups "$site" \
      --policy think --port "${WA_PORTS[0]}" --out "$out/web/boost" "${flags[@]}" > "$LOGS/smoke_boost.log" 2>&1 \
      || { say "smoke boost FAILED (see $LOGS/smoke_boost.log)"; return 1; }
    say "smoke boosting round 1 of $site took $(( ($(date +%s) - t0) / 60 )) min"
    if [[ $SKIP_RESTORE != 1 ]]; then
      web_restore "$site" "$last" "${WA_PORTS[0]}" "$LOGS/smoke_restore.log" || { say "smoke restore FAILED (see $LOGS/smoke_restore.log)"; return 1; }
    fi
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
    sp = r['params'].get('sampled_policy')
    if sp:
        print(f"  boosting on the mean over {sp['n']} sampled thoughts (T = {sp['temperature']}, smoothing {sp['smooth']:.3f})")
    for c in (r['rounds'][0].get('candidates', []) if r['rounds'] else []):
        print(f"  candidate {c['candidate']} (read {', '.join(c['read_demos'])}; scored on {c['scored_demo']}, {c['n_scored_steps']} steps): "
              f"alpha {c['alpha']:.3f}{' (' + c['bound'] + ')' if 'bound' in c else ''}, loss reduction per step "
              f"{c['reduction_per_step']:.3f}, writer prompt {c['writer_prompt_chars']} chars, chosen {c['chosen']}")
        print(f"    note: {c['feedback'][:300]!r}")
    if 't0' in r.get('final', {}):
        t = r['final']['t0']
        print(f"  T = 0 policy on the training steps: loss {t['mean_step_loss_before']:.2f} -> {t['mean_step_loss']:.2f}, "
              f"first choice {t['top1_rate_before']:.2f} -> {t['top1_rate']:.2f}")
for f in sorted(glob.glob(f'{sys.argv[1]}/**/task_*.json', recursive=True)):
    d = json.load(open(f))
    print(f"{d['arm']} {d['env']}: task {d.get('index', d.get('task_id'))} success={d['success']} steps={len(d['steps'])} "
          f"{d['elapsed_seconds'] / max(1, len(d['steps'])):.1f} s/step")
PYEOF
  say "smoke ok (outputs in $out)"
}

# ---- status, summary, export -----------------------------------------------------------------------------------------
phase_status() {
  "$PY" - "$RUNS" "${CFGS[*]}" "$STAGE" "${WEB_SITES[*]:-}" <<'PYEOF'
import collections, glob, json, os, sys
runs, cfgs, stage, sites = sys.argv[1], sys.argv[2].split(), sys.argv[3], sys.argv[4].split()
def cell(f, g):
    if not os.path.exists(f):
        return f'{g}:-'
    r = json.load(open(f))
    b = [x.get('bound') for x in r['feedbacks']]
    return (f"{g}:{r['status']}({len(r['feedbacks'])} feedbacks, sum {sum(x['alpha'] for x in r['feedbacks']):.2f}, "
            f"at clip {b.count('clip')}, at cap {b.count('cap')}, round {len(r['rounds'])})")
def tasks(d):
    return [json.load(open(f)) for f in glob.glob(f'{d}/task_*.json')]
for c in cfgs:
    if stage == 'alf':
        print(f'alf boost   {c:9s} ' + ' '.join(cell(f'{runs}/alf/boost/{c}/{g}.json', g) for g in ['kitchen', 'living_room', 'bedroom', 'bathroom']))
        print(f"alf heldout {c:9s} {'done' if os.path.exists(f'{runs}/alf/heldout/{c}/stage1.json') else '-'}")
        for arm in ('ens', 'fewshot'):
            d = f'{runs}/alf/eval/{c}/{arm}'
            fs = tasks(d)
            print(f"alf eval    {c:9s} {arm:8s} {len(fs):3d}/134 success {sum(t['success'] for t in fs):3d}" + ('  complete' if os.path.exists(f'{d}/.complete') else ''))
    else:
        lite = collections.Counter(r['site'] for r in json.load(open('data/webarena_lite_129.json'))['splits']['lite'])
        for s in sites:
            print(f'web boost   {c:9s} ' + cell(f'{runs}/web/boost_work/{c}/{s}.json', s))
        print(f"web heldout {c:9s} {'done' if os.path.exists(f'{runs}/web/heldout/{c}/stage1.json') else '-'}")
        for s in sites:
            for arm in ('ens', 'fewshot'):
                d = f'{runs}/web/eval/{c}/{arm}/{s}'
                fs = tasks(d)
                print(f"web eval    {c:9s} {s:15s} {arm:8s} {len(fs):3d}/{lite[s]} success {sum(t['success'] for t in fs):3d}" + ('  complete' if os.path.exists(f'{d}/.complete') else ''))
PYEOF
}
phase_summary() { "$PY" analysis/b2_report.py "$RUNS"; }
phase_export() { "$PY" analysis/b2_export.py "$SERVER" "$RUNS" b2cf; }

phase_all() {
  phase_check || return 1
  if "phase_$STAGE"; then say "COMPLETE $SERVER $STAGE ${CFGS[*]}"
  else say "NOT COMPLETE $SERVER $STAGE ${CFGS[*]} (see the FAILED / NOT DONE lines above; the same command resumes)"; return 1; fi
}

for ph in "${PHASES[@]}"; do
  declare -F "phase_$ph" > /dev/null || { echo "unknown phase: $ph" >&2; exit 1; }
  say "=== $SERVER phase $ph (git $(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo ', uncommitted changes'))"
  "phase_$ph"
done
