#!/usr/bin/env bash
# The shared WebArena demonstration pool (ver1 and ver2, every server): collect on this server's container sets, then
# assemble data/webarena_demos.json, which is committed so that the other servers never collect.
#
#   scripts/collect_web_demos.sh [site ...]        (default: all four sites; run under nohup/tmux; resumable)
#
# One stream per container set; a stream goes through the sites in order and takes every n-th task of a site (shard i/n,
# all streams of a site share --work, so they stop together at MAX_SUCCESS successes). Every attempt starts on a freshly
# restored site (gen_demos_webarena.py --restore every), so no attempt can pass on what an earlier attempt left behind.
#
# Environment (defaults): SETS="a b c"  PORTS="8000 8002"  MAX_SUCCESS=13 (ver1: 3 for D + 10 for stage 1; ver2: 10)
#   TRIES=2  RESTORE=every  WORK=runs/web_demos  OUT=data/webarena_demos.json  PYW=/workspace/venvs/webarena/bin/python
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYW=${PYW:-/workspace/venvs/webarena/bin/python}
export JITRL_RELEASE=${JITRL_RELEASE:-$ROOT/third_party/jitrl}
export WA_HOST_ADDR=${WA_HOST_ADDR:-172.17.0.1}
read -ra SETS <<< "${SETS:-a b c}"
read -ra PORTS <<< "${PORTS:-8000 8002}"
MAX_SUCCESS=${MAX_SUCCESS:-13}
TRIES=${TRIES:-2}
RESTORE=${RESTORE:-every}
WORK=${WORK:-runs/web_demos}
OUT=${OUT:-data/webarena_demos.json}
if [[ $# -gt 0 ]]; then SITES=("$@"); else SITES=(shopping shopping_admin gitlab reddit); fi
LOGS=logs/web_demos
mkdir -p "$LOGS" "$WORK"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }

stream() {  # set index: the sites in order, shard i/n of each
  local i=$1 n=${#SETS[@]} site s=0
  for site in "${SITES[@]}"; do
    local p=${PORTS[$(( (i + s) % ${#PORTS[@]} ))]}; s=$((s + 1))
    say "start $site set ${SETS[$i]} shard $i/$n port $p"
    "$PYW" ver1/gen_demos_webarena.py collect --site "$site" --site_set "${SETS[$i]}" --shard "$i/$n" --port "$p" \
      --max_success "$MAX_SUCCESS" --tries "$TRIES" --restore "$RESTORE" --work "$WORK" \
      >> "$LOGS/${site}_${SETS[$i]}.log" 2>&1 || { say "FAILED $site set ${SETS[$i]} (see $LOGS/${site}_${SETS[$i]}.log)"; return 1; }
    say "done  $site set ${SETS[$i]}"
  done
}

say "=== collect ${SITES[*]} on sets ${SETS[*]} (git $(git rev-parse --short HEAD 2>/dev/null || echo none))"
pids=()
for i in "${!SETS[@]}"; do stream "$i" & pids+=($!); done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
"$PYW" ver1/gen_demos_webarena.py assemble --work "$WORK" --out "$OUT" | tee -a "$LOGS/progress.txt"
[[ $fail == 0 ]] && say "COMPLETE: commit $OUT" || { say "some streams FAILED; rerun to resume"; exit 1; }
