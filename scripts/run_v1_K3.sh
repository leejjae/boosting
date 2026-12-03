#!/usr/bin/env bash
# ver1, K = 3, on one of the three servers. Groups (ALFWorld task types, WebArena sites) are split by server and every
# step of a group (demonstrations, boosting, stage 1, all arms, the no-few-shot ablation) runs on the server that owns
# it, so the arms of a group are always compared on the same hardware.
#
#   scripts/run_v1_K3.sh <server> [phase ...]          (run it under tmux/nohup; every step is resumable)
#
#   server  s5090  this server, 2 x RTX 5090, container sets a b c   WebArena shopping         ALFWorld clean, look
#           a3090  4 x RTX 3090, container sets a b                  WebArena shopping_admin   ALFWorld simple, heat
#           b3090  4 x RTX 3090, container sets a b                  WebArena gitlab, reddit   ALFWorld cool, two_obj
#   phase   check      endpoints, data, venvs, site URLs, restore connection (changes nothing)
#           serve      start vLLM (s5090: split, 3090: pairs) and wait until :8000 and :8002 answer
#           alf_boost  ALFWorld boosting (+ --no_fewshot ablation) and stage 1
#           alf_eval   ALFWorld evaluation: 4 arms (+ 4 ablation arms), --shard over ALF_SHARDS processes per arm
#           web_demos  check the shared pool data/webarena_demos.json (collected once by scripts/collect_web_demos.sh
#                      with a site restore before every attempt, committed; no server collects on its own)
#           web_boost  WebArena boosting (+ ablation) and stage 1
#           web_eval   WebArena evaluation: per site, rounds of (restore every set used, one arm per set)
#           smoke      small end-to-end test in runs/v1_smoke: unit tests, ALFWorld boost (T=1, N=2) of one task
#                      type + evaluation of 1 task, WebArena import path of the evaluation, demonstration attempt of 1
#                      read-only task after a site restore; seconds/step
#           status     completed / expected files of every step of this server
#           summary    print the summaries of this server's results
#           all        (default) check; (alf_boost -> alf_eval) in parallel with (web_demos -> web_boost -> web_eval)
#
# Environment (defaults):  PY=/workspace/venvs/jitrl/bin/python  PYW=/workspace/venvs/webarena/bin/python
#   JITRL_RELEASE=third_party/jitrl  WA_HOST_ADDR=172.17.0.1  RUNS=runs/v1  K=3  MAX_SUCCESS=13 (3 for D +
#   10 for stage 1)  ABLATION=1 (0 = skip the --no_fewshot arms)  ALF_SHARDS=2  SKIP_RESTORE=0
#
# Merging: copy runs/v1/{alf_K3,alf_K3_nofs,web_K3,web_K3_nofs} of the three servers into one tree (file names are
# per group / task, stage 1 reports are stage1_<server>.json), then  python analysis/summarize.py ver1 <eval dir>.
set -euo pipefail
SERVER=${1:?usage: scripts/run_v1_K3.sh s5090|a3090|b3090 [phase ...]}
shift
PHASES=("${@:-all}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYW=${PYW:-/workspace/venvs/webarena/bin/python}
export JITRL_RELEASE=${JITRL_RELEASE:-$ROOT/third_party/jitrl}
export WA_HOST_ADDR=${WA_HOST_ADDR:-172.17.0.1}
RUNS=${RUNS:-runs/v1}
K=${K:-3}
MAX_SUCCESS=${MAX_SUCCESS:-13}
ABLATION=${ABLATION:-1}
ALF_SHARDS=${ALF_SHARDS:-2}
SKIP_RESTORE=${SKIP_RESTORE:-0}
PORT=(8000 8002)
ALF_DEMOS=data/alfworld_demos.json
WEB_DEMOS=${WEB_DEMOS:-data/webarena_demos.json}
RESTORE=$JITRL_RELEASE/experiments/webarena_sd/site_restore.py

case "$SERVER" in
  s5090) SETS=(a b c); WEB_SITES=(shopping); ALF_GROUPS=(pick_clean_then_place_in_recep look_at_obj_in_light); SERVE=split ;;
  a3090) SETS=(a b); WEB_SITES=(shopping_admin); ALF_GROUPS=(pick_and_place_simple pick_heat_then_place_in_recep); SERVE=pairs ;;
  b3090) SETS=(a b); WEB_SITES=(gitlab reddit); ALF_GROUPS=(pick_cool_then_place_in_recep pick_two_obj_and_place); SERVE=pairs ;;
  *) echo "unknown server: $SERVER (s5090 | a3090 | b3090)" >&2; exit 1 ;;
esac

# variant name -> boost folder suffix, extra boost flag, --eval_demos
VARIANTS=(main)
[[ "$ABLATION" == 1 ]] && VARIANTS+=(nofs)
suffix() { [[ $1 == nofs ]] && echo _nofs || true; }
boost_flag() { [[ $1 == nofs ]] && echo --no_fewshot || true; }
eval_demos() { [[ $1 == nofs ]] && echo none || echo all; }

LOGS=${LOGS:-logs/v1_K${K}/$SERVER}
mkdir -p "$LOGS" "$RUNS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }

# background jobs of the current (sub)shell: bg <name> <command ...>; join waits for all and fails if any failed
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

site_url() {  # site set -> URL of the page the restore check also uses
  local base off
  case $1 in shopping) base=7770 ;; shopping_admin) base=7780 ;; gitlab) base=8023 ;; reddit) base=9999 ;; esac
  case $2 in a) off=0 ;; b) off=10000 ;; c) off=20000 ;; esac
  echo "http://$WA_HOST_ADDR:$((base + off))/"
}

phase_check() {
  local bad=0 p set site code
  for p in "${PORT[@]}"; do
    if curl -sf -m 5 "localhost:$p/v1/models" > /dev/null; then say "ok   vLLM :$p"; else say "MISSING vLLM :$p (phase serve)"; bad=1; fi
  done
  for f in vllm_*.log; do  # the servers started by scripts/serve_vllm.sh from this folder
    [[ -f $f ]] || continue
    if grep -q "dtype=torch.float16" "$f"; then say "BROKEN $f: float16 server (overflows on long prompts); restart with scripts/serve_vllm.sh (bfloat16)"; bad=1
    elif grep -q "dtype=torch.bfloat16" "$f"; then say "ok   $f bfloat16"; fi
  done
  for f in "$ALF_DEMOS" data/alfworld_valid_unseen_134.json data/webarena_lite_129.json "$RESTORE" \
           "$JITRL_RELEASE/experiments/webarena_sd/host/host_restore_connection.json"; do
    if [[ -e $f ]]; then say "ok   $f"; else say "MISSING $f"; bad=1; fi
  done
  [[ -d ${ALFWORLD_DATA:-/workspace/alfworld_data} ]] && say "ok   ALFWORLD_DATA" || { say "MISSING ${ALFWORLD_DATA:-/workspace/alfworld_data}"; bad=1; }
  "$PY" -c 'import alfworld, numpy' 2>/dev/null && say "ok   $PY (alfworld)" || { say "BROKEN $PY (import alfworld)"; bad=1; }
  "$PYW" -c 'import browsergym.core, numpy' 2>/dev/null && say "ok   $PYW (browsergym)" || { say "BROKEN $PYW (import browsergym)"; bad=1; }
  for set in "${SETS[@]}"; do for site in "${WEB_SITES[@]}"; do
    code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$(site_url "$site" "$set")" || true)
    if [[ $code == 200 || $code == 302 ]]; then say "ok   $site set $set ($code)"; else say "DOWN $site set $set ($(site_url "$site" "$set") -> $code)"; bad=1; fi
  done; done
  if [[ $SKIP_RESTORE != 1 ]]; then  # plan only: tests the SSH connection to the Docker host, changes nothing
    if "$PYW" "$RESTORE" "${WEB_SITES[0]}" --set "${SETS[0]}" > "$LOGS/check_restore.log" 2>&1; then say "ok   restore connection (plan only)"
    else say "BROKEN restore connection (see $LOGS/check_restore.log)"; bad=1; fi
  fi
  [[ $bad == 0 ]] && say "check passed" || { say "check FAILED"; return 1; }
}

phase_serve() {
  if curl -sf -m 5 "localhost:${PORT[0]}/v1/models" > /dev/null && curl -sf -m 5 "localhost:${PORT[1]}/v1/models" > /dev/null; then
    say "vLLM already up on :${PORT[0]} and :${PORT[1]}"; return 0
  fi
  TOPK=${TOPK:-20} scripts/serve_vllm.sh "$SERVE"
  local p t
  for p in "${PORT[@]}"; do
    for t in $(seq 1 120); do curl -sf -m 5 "localhost:$p/v1/models" > /dev/null && break; sleep 10; done
    curl -sf -m 5 "localhost:$p/v1/models" > /dev/null || { say "vLLM :$p did not come up (see vllm_*.log)"; return 1; }
    say "vLLM :$p up"
  done
}

phase_alf_boost() {
  local v i
  for v in "${VARIANTS[@]}"; do
    for i in "${!ALF_GROUPS[@]}"; do  # main: group i on port i; ablation: swapped, so both endpoints get one of each
      local off=0; [[ $v == nofs ]] && off=1
      local p=${PORT[$(( (i + off) % 2 ))]}
      bg "alf_boost_${v}_${ALF_GROUPS[$i]}" "$PY" ver1/boost.py --env alfworld --demos "$ALF_DEMOS" --K "$K" \
         --groups "${ALF_GROUPS[$i]}" $(boost_flag $v) --port "$p" --out "$RUNS/alf_K${K}$(suffix $v)"
    done
  done
  join || return 1
  for i in "${!VARIANTS[@]}"; do
    v=${VARIANTS[$i]}
    bg "alf_stage1_$v" "$PY" ver1/stage1.py --env alfworld --boost "$RUNS/alf_K${K}$(suffix $v)" --demos "$ALF_DEMOS" \
       --eval_demos "$(eval_demos $v)" --port "${PORT[$((i % 2))]}" --report "stage1_${SERVER}.json"
  done
  join
}

phase_alf_eval() {
  local v arm s p
  for v in "${VARIANTS[@]}"; do
    for arm in fewshot context ens1 ens; do
      # fewshot/context share prompts (context also scores the few-shot prompt), ens1/ens send identical prompts:
      # each pair stays on one endpoint for the prefix cache; the ablation uses the other assignment
      case "$v:$arm" in main:fewshot|main:context|nofs:ens1|nofs:ens) p=${PORT[0]} ;; *) p=${PORT[1]} ;; esac
      for s in $(seq 0 $((ALF_SHARDS - 1))); do
        bg "alf_eval_${v}_${arm}_$s" "$PY" ver1/evaluate.py --env alfworld --boost "$RUNS/alf_K${K}$(suffix $v)" \
           --demos "$ALF_DEMOS" --arm "$arm" --eval_demos "$(eval_demos $v)" --port "$p" --shard "$s/$ALF_SHARDS" \
           --out "$RUNS/alf_K${K}$(suffix $v)/eval"
      done
    done
  done
  join
}

phase_web_demos() {  # the pool is shared and committed (scripts/collect_web_demos.sh); here it is only checked
  [[ -f $WEB_DEMOS ]] || { say "MISSING $WEB_DEMOS: git pull (it is collected once by scripts/collect_web_demos.sh)"; return 1; }
  local site n
  for site in "${WEB_SITES[@]}"; do
    n=$("$PYW" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['groups'].get(sys.argv[2], [])))" "$WEB_DEMOS" "$site") || return 1
    say "web demos $site: $n in $WEB_DEMOS"
    (( n >= K )) || { say "$site has $n < K=$K demonstrations in $WEB_DEMOS"; return 1; }
    (( n >= K + 10 )) || say "warning: $site has $n < K+10 demonstrations, stage 1 validates on $((n - K))"
  done
}

phase_web_boost() {
  local v i
  phase_web_demos || return 1
  for v in "${VARIANTS[@]}"; do
    for i in "${!WEB_SITES[@]}"; do
      local off=0; [[ $v == nofs ]] && off=1
      local p=${PORT[$(( (i + off) % 2 ))]}
      bg "web_boost_${v}_${WEB_SITES[$i]}" "$PYW" ver1/boost.py --env webarena --demos "$WEB_DEMOS" --K "$K" \
         --groups "${WEB_SITES[$i]}" $(boost_flag $v) --port "$p" --out "$RUNS/web_K${K}$(suffix $v)"
    done
  done
  join || return 1
  for i in "${!VARIANTS[@]}"; do  # validation = the demonstrations after D (pool[K:K+10])
    v=${VARIANTS[$i]}
    bg "web_stage1_$v" "$PYW" ver1/stage1.py --env webarena --boost "$RUNS/web_K${K}$(suffix $v)" --demos "$WEB_DEMOS" \
       --val_from "$K" --n_val 10 --eval_demos "$(eval_demos $v)" --port "${PORT[$((i % 2))]}" --report "stage1_${SERVER}.json"
  done
  join
}

web_eval_job() {  # variant arm site set port: one arm on one site and container set, marked complete on success
  local v=$1 arm=$2 site=$3 set=$4 p=$5 out="$RUNS/web_K${K}$(suffix $1)/eval"
  "$PYW" ver1/evaluate.py --env webarena --boost "$RUNS/web_K${K}$(suffix $v)" --demos "$WEB_DEMOS" --arm "$arm" \
    --eval_demos "$(eval_demos $v)" --site "$site" --site_set "$set" --port "$p" --out "$out" || return 1
  mkdir -p "$out/$arm/$site"
  touch "$out/$arm/$site/.complete"
}

web_site_eval() {  # one site: rounds of len(SETS) arms, every set restored before its arm starts
  local site=$1 n=${#SETS[@]} r=0 v arm j i
  local jobs=()
  for v in "${VARIANTS[@]}"; do for arm in fewshot context ens1 ens; do jobs+=("$v:$arm"); done; done
  while (( r * n < ${#jobs[@]} )); do
    local batch=("${jobs[@]:$((r * n)):$n}")
    local todo=()
    for i in "${!batch[@]}"; do
      v=${batch[$i]%%:*}; arm=${batch[$i]#*:}
      [[ -f "$RUNS/web_K${K}$(suffix $v)/eval/$arm/$site/.complete" ]] || todo+=("$i")
    done
    if (( ${#todo[@]} )); then
      say "web_eval $site round $((r + 1)): ${batch[*]}"
      if [[ $SKIP_RESTORE != 1 ]]; then
        for i in "${todo[@]}"; do bg "restore_${site}_${SETS[$i]}_r$((r + 1))" "$PYW" "$RESTORE" "$site" --set "${SETS[$i]}" --execute; done
        join || return 1
      fi
      for i in "${todo[@]}"; do
        v=${batch[$i]%%:*}; arm=${batch[$i]#*:}
        bg "web_eval_${v}_${arm}_${site}" web_eval_job "$v" "$arm" "$site" "${SETS[$i]}" "${PORT[$((i % 2))]}"
      done
      join || return 1
    fi
    r=$((r + 1))
  done
}

phase_web_eval() {
  local site pids=() fail=0 p
  for site in "${WEB_SITES[@]}"; do ( web_site_eval "$site" ) & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  return $fail
}

phase_summary() {
  local v
  for v in "${VARIANTS[@]}"; do
    for d in "$RUNS/alf_K${K}$(suffix $v)" "$RUNS/web_K${K}$(suffix $v)"; do
      [[ -d $d ]] || continue
      echo "== $d"; "$PY" analysis/summarize.py boost "$d" || true
      [[ -d $d/eval ]] && { "$PY" analysis/summarize.py ver1 "$d/eval" || true; }
    done
  done
}

phase_smoke() {
  local out=runs/v1_smoke g=${ALF_GROUPS[0]} site=${WEB_SITES[0]} last=${SETS[${#SETS[@]}-1]} f
  for f in tests/test_*.py; do "$PY" "$f" > "$LOGS/smoke_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED"; return 1; }; done
  say "unit tests ok"
  bg smoke_alf_boost "$PY" ver1/boost.py --env alfworld --demos "$ALF_DEMOS" --K "$K" --T 1 --N 2 --groups "$g" \
     --port "${PORT[0]}" --out "$out/alf"
  "$PYW" - "$last" > "$LOGS/smoke_web_imports.log" 2>&1 <<'PYEOF' || { say "WebArena evaluation imports BROKEN (see $LOGS/smoke_web_imports.log)"; return 1; }
import sys  # the import order of ver1/evaluate.py, then what the WebArena runner and the restore import
sys.path.insert(0, 'ver1'); import v1common  # noqa: E401,F401
sys.path.insert(0, '.'); from boost.envs import webarena as W
W.setup(8000, sys.argv[1])
import common, evaluate, site_restore  # noqa: E401,F401
assert hasattr(common, 'load_env') and hasattr(evaluate, 'TaskEvaluator'), (common.__file__, evaluate.__file__)
PYEOF
  say "WebArena evaluation imports ok"
  bg smoke_web_demo "$PYW" ver1/gen_demos_webarena.py collect --site "$site" --site_set "$last" --limit 1 --tries 1 \
     --skip_state_change --port "${PORT[1]}" --work "$out/web_demos"
  join || return 1
  bg smoke_alf_eval "$PY" ver1/evaluate.py --env alfworld --boost "$out/alf" --demos "$ALF_DEMOS" --arm ens --limit 1 \
     --port "${PORT[0]}" --out "$out/alf/eval"
  join || return 1
  "$PY" - "$out" <<'PYEOF'
import glob, json, sys
out = sys.argv[1]
for name, pat in (('ALFWorld boost', f'{out}/alf/*.json'), ('ALFWorld eval', f'{out}/alf/eval/*/task_*.json'),
                  ('WebArena demo', f'{out}/web_demos/*/task_*.json')):
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        if 'group' in d:
            fin = d.get('final') or {}
            print(f"{name}: {d['group']} status={d['status']} feedbacks={len(d['feedbacks'])} "
                  f"loss {d['stage0']['mean_step_loss']:.3f} -> {fin.get('mean_step_loss', float('nan')):.3f}")
        elif 'error' in d:
            print(f'{name}: task {d["task_id"]} ERROR {d["error"][:200]}')
        else:
            n = max(1, len(d['steps']))
            print(f"{name}: task {d.get('index', d.get('task_id'))} success={d['success']} steps={len(d['steps'])} "
                  f"{d['elapsed_seconds'] / n:.1f} s/step")
PYEOF
  say "smoke done (outputs in $out, separate from the real run)"
}

phase_status() {
  "$PY" - "$RUNS" "$K" "$ABLATION" "${ALF_GROUPS[*]}" "${WEB_SITES[*]}" <<'PYEOF'
import collections, glob, json, os, sys
runs, K, abl, alf_groups, web_sites = sys.argv[1], sys.argv[2], sys.argv[3] == '1', sys.argv[4].split(), sys.argv[5].split()
variants = [('main', '')] + ([('nofs', '_nofs')] if abl else [])
plan = json.load(open('data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen_all']
n_alf = sum(t['task_type'] in alf_groups for t in plan)
lite = collections.Counter(r['site'] for r in json.load(open('data/webarena_lite_129.json'))['splits']['lite'])
def boosted(d, groups):
    st = {}
    for g in groups:
        f = f'{d}/{g}.json'
        st[g] = json.load(open(f))['status'] if os.path.exists(f) else '-'
    return ' '.join(f'{g}:{s}' for g, s in st.items())
pool = json.load(open('data/webarena_demos.json'))['groups'] if os.path.exists('data/webarena_demos.json') else {}
for site in web_sites:
    print(f'web demos {site:15s} {len(pool.get(site, []))} in data/webarena_demos.json')
for v, suf in variants:
    a, w = f'{runs}/alf_K{K}{suf}', f'{runs}/web_K{K}{suf}'
    print(f'[{v}] alf boost  {boosted(a, alf_groups)}')
    print(f'[{v}] web boost  {boosted(w, web_sites)}')
    for arm in ('fewshot', 'context', 'ens1', 'ens'):
        n = len(glob.glob(f'{a}/eval/{arm}/task_*.json'))
        web = ' '.join(f"{s} {len(glob.glob(f'{w}/eval/{arm}/{s}/task_*.json'))}/{lite[s]}" for s in web_sites)
        print(f'[{v}] {arm:8s} alf {n}/{n_alf}   web {web}')
PYEOF
}

phase_all() {
  phase_check || return 1
  ( phase_alf_boost && phase_alf_eval ) & local a=$!
  ( phase_web_demos && phase_web_boost && phase_web_eval ) & local w=$!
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
