#!/usr/bin/env bash
# ver2 (one task, several trials, world-model boosting between trials) on one of the three servers. The ALFWorld groups
# of a server are the same as in ver1 (scripts/run_v1_K3.sh). WebArena differs: reddit runs on s5090 (3 container sets)
# instead of b3090, because the trial-time learning makes ver2 several times slower per task and b3090 would otherwise
# hold 49 tasks on 2 sets of slower GPUs.
#
#   scripts/run_v2.sh <server> [phase ...]          (run it under tmux/nohup; every step is resumable)
#
#   server  s5090  2 x RTX 5090, container sets a b c   WebArena shopping, reddit ALFWorld clean, look
#           a3090  4 x RTX 3090, container sets a b     WebArena shopping_admin   ALFWorld simple, heat
#           b3090  4 x RTX 3090, container sets a b     WebArena gitlab           ALFWorld cool, two_obj
#   phase   check   = scripts/run_v1_K3.sh <server> check (endpoints, data, venvs, sites, restore connection)
#           serve   = scripts/run_v1_K3.sh <server> serve
#           stage0  spec_ver2 6.1 on the expert demonstrations (ALFWorld pool, shared WebArena pool); no episode
#           alf     ALFWorld: 4 arms x ALF_SHARDS processes, TRIALS trials per task
#           web     WebArena: one stream per container set, each taking every n-th task of the site; passes of arms
#                   (WEB_PASSES, default "none,ens context,ens1": the main comparison first), within a pass task by
#                   task with every arm of the pass, so partial results compare arms on the same tasks; every trial
#                   starts on a freshly restored site (ver2/run.py --restore every)
#           smoke   1 ALFWorld task and 1 WebArena task, 2 trials, T=1 N=2, arm ens, in runs/v2_smoke; seconds/trial
#           status  trial files done / expected
#           summary success rate per arm and trial
#           all     (default) check; stage0; alf in parallel with web
#
# Environment (defaults): PY=/workspace/venvs/jitrl/bin/python  PYW=/workspace/venvs/webarena/bin/python
#   RUNS=runs/v2  TRIALS=5  ALF_SHARDS=2  ARMS="none context ens1 ens"  V2_FLAGS="" (extra ver2/run.py flags, e.g. an
#   ablation of 6.3: "--no_refit"; give such a run its own RUNS)
set -euo pipefail
SERVER=${1:?usage: scripts/run_v2.sh s5090|a3090|b3090 [phase ...]}
shift
PHASES=("${@:-all}")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-/workspace/venvs/jitrl/bin/python}
PYW=${PYW:-/workspace/venvs/webarena/bin/python}
export JITRL_RELEASE=${JITRL_RELEASE:-$ROOT/third_party/jitrl}
export WA_HOST_ADDR=${WA_HOST_ADDR:-172.17.0.1}
RUNS=${RUNS:-runs/v2}
TRIALS=${TRIALS:-5}
ALF_SHARDS=${ALF_SHARDS:-2}
read -ra ARMS <<< "${ARMS:-none context ens1 ens}"
read -ra EXTRA <<< "${V2_FLAGS:-}"
read -ra WEB_PASSES <<< "${WEB_PASSES:-none,ens context,ens1}"  # WebArena: arms of each pass, run task by task
PORT=(8000 8002)
ALF_DEMOS=data/alfworld_demos.json
WEB_DEMOS=data/webarena_demos.json

case "$SERVER" in
  s5090) SETS=(a b c); WEB_SITES=(shopping reddit); ALF_GROUPS=(pick_clean_then_place_in_recep look_at_obj_in_light) ;;
  a3090) SETS=(a b); WEB_SITES=(shopping_admin); ALF_GROUPS=(pick_and_place_simple pick_heat_then_place_in_recep) ;;
  b3090) SETS=(a b); WEB_SITES=(gitlab); ALF_GROUPS=(pick_cool_then_place_in_recep pick_two_obj_and_place) ;;
  *) echo "unknown server: $SERVER (s5090 | a3090 | b3090)" >&2; exit 1 ;;
esac
ALF_CSV=$(IFS=,; echo "${ALF_GROUPS[*]}")
WEB_CSV=$(IFS=,; echo "${WEB_SITES[*]}")

LOGS=${LOGS:-logs/v2/$SERVER}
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

phase_check() { scripts/run_v1_K3.sh "$SERVER" check; }
phase_serve() { scripts/run_v1_K3.sh "$SERVER" serve; }

phase_stage0() {  # a diagnostic on demonstrations; the trials themselves use none, so a missing pool only skips it
  bg stage0_alf "$PY" ver2/stage0.py --env alfworld --demos "$ALF_DEMOS" --groups "$ALF_CSV" --n_demos 10 \
     --port "${PORT[0]}" --out "$RUNS/stage0_alf" --report "stage0_${SERVER}.json"
  if [[ -f $WEB_DEMOS ]]; then
    bg stage0_web "$PYW" ver2/stage0.py --env webarena --demos "$WEB_DEMOS" --groups "$WEB_CSV" --n_demos 10 \
       --port "${PORT[1]}" --out "$RUNS/stage0_web" --report "stage0_${SERVER}.json"
  else
    say "skip stage0_web: no $WEB_DEMOS yet (run 'scripts/run_v2.sh $SERVER stage0' again after git pull)"
  fi
  join
}

phase_alf() {
  local a s k=0
  for a in "${ARMS[@]}"; do
    for s in $(seq 0 $((ALF_SHARDS - 1))); do
      bg "alf_${a}_$s" "$PY" ver2/run.py --env alfworld --arm "$a" --trials "$TRIALS" --groups "$ALF_CSV" \
         --shard "$s/$ALF_SHARDS" --port "${PORT[$((k % 2))]}" --out "$RUNS/alf" "${EXTRA[@]}"
      k=$((k + 1))
    done
  done
  join
}

web_stream() {  # set index: shard i/n of each site; per pass, task after task, every arm of the pass on the task
  local i=$1 n=${#SETS[@]} site pass a tid
  for pass in "${WEB_PASSES[@]}"; do
    for site in "${WEB_SITES[@]}"; do
      local tids
      tids=$("$PY" -c "import json,sys; r=[x['task_id'] for x in json.load(open('data/webarena_lite_129.json'))['splits']['lite'] if x['site']==sys.argv[1]]; print(' '.join(str(t) for k,t in enumerate(r) if k%int(sys.argv[3])==int(sys.argv[2])))" "$site" "$i" "$n")
      say "web pass $pass $site set ${SETS[$i]} shard $i/$n: $(wc -w <<< "$tids") tasks"
      for tid in $tids; do
        for a in ${pass//,/ }; do
          [[ -f $RUNS/web/$a/$site/task_$(printf %04d "$tid")/trial_$(printf %02d "$TRIALS").json ]] && continue
          "$PYW" ver2/run.py --env webarena --arm "$a" --trials "$TRIALS" --site "$site" --site_set "${SETS[$i]}" \
            --shard "$i/$n" --task_ids "$tid" --port "${PORT[$((i % 2))]}" --out "$RUNS/web" "${EXTRA[@]}" \
            >> "$LOGS/web_${site}_${SETS[$i]}.log" 2>&1 || { say "FAILED web $site task $tid $a set ${SETS[$i]} (see $LOGS/web_${site}_${SETS[$i]}.log)"; return 1; }
        done
      done
      say "done  web pass $pass $site set ${SETS[$i]}"
    done
  done
}

phase_web() {
  local i pids=() fail=0
  for i in "${!SETS[@]}"; do web_stream "$i" & pids+=($!); done
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  return $fail
}

phase_smoke() {
  local out=runs/v2_smoke last=${SETS[${#SETS[@]}-1]}
  for f in tests/test_*.py; do "$PY" "$f" > "$LOGS/smoke_$(basename "$f" .py).log" 2>&1 || { say "unit test $f FAILED"; return 1; }; done
  say "unit tests ok"
  bg smoke_alf "$PY" ver2/run.py --env alfworld --arm ens --trials 2 --T 1 --N 2 --groups "${ALF_GROUPS[0]}" --limit 1 \
     --port "${PORT[0]}" --out "$out/alf"
  bg smoke_web "$PYW" ver2/run.py --env webarena --arm ens --trials 2 --T 1 --N 2 --site "${WEB_SITES[0]}" \
     --site_set "$last" --limit 1 --port "${PORT[1]}" --out "$out/web"
  join || return 1
  "$PY" - "$out" <<'PYEOF'
import glob, json, sys
for f in sorted(glob.glob(f'{sys.argv[1]}/*/*/**/trial_*.json', recursive=True)):
    r = json.load(open(f))
    tl = r.get('trial_log') or {}
    print(f"{r['env']} task {r.get('index', r.get('task_id'))} trial {r['trial']}: success={r['success']} steps={len(r['steps'])} "
          f"act {r['act_seconds']:.0f}s learn {tl.get('seconds', 0):.0f}s restore {r.get('restore_seconds')}s "
          f"feedbacks after={len((r.get('learner') or {}).get('feedbacks', []))}")
PYEOF
  say "smoke done (outputs in $out, separate from the real run)"
}

phase_status() {
  "$PY" - "$RUNS" "$TRIALS" "${ARMS[*]}" "${ALF_GROUPS[*]}" "${WEB_SITES[*]}" <<'PYEOF'
import collections, glob, json, os, sys
runs, trials, arms, alf_groups, web_sites = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(), sys.argv[4].split(), sys.argv[5].split()
plan = json.load(open('data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen_all']
alf_idx = {t['index'] for t in plan if t['task_type'] in alf_groups}
lite = collections.Counter(r['site'] for r in json.load(open('data/webarena_lite_129.json'))['splits']['lite'])
for name in ('stage0_alf', 'stage0_web'):
    f = glob.glob(f'{runs}/{name}/stage0_*.json')
    print(f'{name}: ' + (', '.join(sorted(json.load(open(f[0]))['groups'])) if f else '-'))
for a in arms:
    n = sum(int(os.path.basename(os.path.dirname(f))[5:]) in alf_idx for f in glob.glob(f'{runs}/alf/{a}/task_*/trial_*.json'))
    web = ' '.join(f"{s} {len(glob.glob(f'{runs}/web/{a}/{s}/task_*/trial_*.json'))}/{lite[s] * trials}" for s in web_sites)
    print(f'{a:8s} alf {n}/{len(alf_idx) * trials} trials   web {web}')
PYEOF
}

phase_summary() {
  local d
  for d in "$RUNS/alf" "$RUNS/web"; do [[ -d $d ]] && { echo "== $d"; "$PY" analysis/summarize.py ver2 "$d" || true; }; done
}

phase_all() {
  phase_check || return 1
  phase_stage0 || return 1
  phase_alf & local a=$!
  phase_web & local w=$!
  local fail=0
  wait $a || { say "ALFWorld FAILED"; fail=1; }
  wait $w || { say "WebArena FAILED"; fail=1; }
  [[ $fail == 0 ]] && say "COMPLETE $SERVER" || return 1
}

for ph in "${PHASES[@]}"; do
  declare -F "phase_$ph" > /dev/null || { echo "unknown phase: $ph" >&2; exit 1; }
  say "=== $SERVER ver2 phase $ph (git $(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo ', uncommitted changes'))"
  "phase_$ph"
done
