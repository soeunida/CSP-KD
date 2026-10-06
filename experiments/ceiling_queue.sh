#!/usr/bin/env bash
# Q1 gate-ceiling cells. Separate from results/parallel/jobs.txt on purpose:
# that queue is shared with the concurrent session and `build` rewrites it, so
# appending here would be lost on their next rebuild.
#
# Drains one job list across the given GPUs, one job per GPU at a time, and
# skips any cell whose result JSON already exists (so a restart is free).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="${CSPKD_PYTHON:-/home/soeun/anaconda3/envs/pqclean/bin/python}"
# which experiment this queue drains; every script it drives exposes
# --print-out so the runner never rebuilds a naming rule.
SCRIPT="${CEIL_SCRIPT:-run_gate_ceiling.py}"
JOBS="${CEIL_JOBS:-$ROOT/results/gate_ceiling/jobs.txt}"
LOCK="$JOBS.lock"
CUR="$JOBS.cursor"
LOG="${CEIL_LOG:-$ROOT/results/gate_ceiling/run.log}"
LOGDIR="$(dirname "$LOG")"

build() {
  mkdir -p "$(dirname "$JOBS")"
  : > "$JOBS"
  for ds in ${DSETS:-imdb amazon newsgroups}; do
    for s in ${SEEDS:-42 123 456}; do
      echo "--dataset $ds --seed $s --ratio 0.3 --bits 3 --gate-frac 0.2" >> "$JOBS"
    done
  done
  echo 0 > "$CUR"
  echo "$(wc -l < "$JOBS") jobs -> $JOBS"
}

work() {
  local gpu="$1" n line
  while :; do
    line=$(flock "$LOCK" -c "
      n=\$(cat '$CUR' 2>/dev/null || echo 0);
      l=\$(sed -n \"\$((n+1))p\" '$JOBS');
      echo \$((n+1)) > '$CUR';
      printf '%s' \"\$l\"")
    [ -z "$line" ] && break
    # resumable: ask the script where it writes rather than rebuilding its
    # naming rule here. Mirroring it in bash silently skipped cells three times,
    # once for each knob that was added to the name and not to the mirror.
    out=$($PY "$HERE/$SCRIPT" $line --print-out 2>/dev/null)
    tag=$(basename "${out%.json}")
    if [ -z "$out" ]; then echo "[gpu$gpu] cannot resolve out for: $line" >> "$LOG"; continue; fi
    if [ -f "$out" ]; then echo "[gpu$gpu] skip $tag" >> "$LOG"; continue; fi
    # A second job list can name the same cell as this one. The result-file
    # check only catches *finished* cells, so two workers otherwise run the same
    # config concurrently and write the same JSON. Claim it first; mkdir is the
    # atomic primitive here.
    claim="$ROOT/results/.running/$tag"
    mkdir -p "$(dirname "$claim")"
    if ! mkdir "$claim" 2>/dev/null; then
      echo "[gpu$gpu] claimed elsewhere, skip $tag" >> "$LOG"; continue
    fi
    echo "[gpu$gpu] $(date +%H:%M:%S) start $tag" >> "$LOG"
    env CUDA_VISIBLE_DEVICES="$gpu" TOKENIZERS_PARALLELISM=false \
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
        NUMEXPR_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY "$HERE/$SCRIPT" $line \
        >> "$LOGDIR/${tag}.log" 2>&1
    rc=$?; rmdir "$claim" 2>/dev/null
    echo "[gpu$gpu] $(date +%H:%M:%S) done $tag rc=$rc" >> "$LOG"
  done
  echo "[gpu$gpu] drained" >> "$LOG"
}

case "${1:-}" in
  build) build ;;
  work)  work "$2" ;;
  launch)
    shift
    [ -s "$JOBS" ] || build
    for g in "$@"; do nohup bash "$0" work "$g" >/dev/null 2>&1 & done
    echo "launched on: $* (log: $LOG)" ;;
  status)
    echo "cursor $(cat "$CUR" 2>/dev/null) / $(wc -l < "$JOBS" 2>/dev/null)"
    ls -1 "$ROOT"/results/gate_ceiling/*.json 2>/dev/null | wc -l | xargs echo "results:"
    tail -8 "$LOG" 2>/dev/null ;;
  *) echo "usage: $0 {build|launch <gpus...>|status}" ;;
esac
