#!/usr/bin/env bash
# Evidence-selector experiment queue.
#
#   ./evidence_queue.sh build
#   ./evidence_queue.sh launch <HOURS> <GPU> [GPU...]
#
# Runs on GPUs the other session's queue is not using. Resumable: a job whose
# result JSON exists is skipped, and a job that fails twice in a row is
# blacklisted rather than retried forever.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="${CSPKD_PYTHON:-/home/soeun/anaconda3/envs/pqclean/bin/python}"
OUT="$ROOT/results/evidence"
JOBS="$OUT/jobs.txt"; CURSOR="$JOBS.cursor"; LOCK="$JOBS.lock"
PASS="$OUT/.pass"; FAILDIR="$OUT/.fails"; MAX_PASSES=3; MAX_FAILS=2

DATASETS="${CSPKD_DATASETS:-imdb newsgroups amazon}"
SEEDS="${CSPKD_SEEDS:-42 123 456}"
RATIOS="${CSPKD_RATIOS:-0.7 0.5}"
WEIGHTS="${CSPKD_WEIGHTS:-0.5}"

build() {
  mkdir -p "$OUT" "$FAILDIR"
  : > "$JOBS"
  # r=0.7 first across all datasets/seeds, so a full picture exists early even
  # if the budget runs out before the r=0.5 sweep finishes.
  for r in $RATIOS; do
    for ds in $DATASETS; do
      for s in $SEEDS; do
        for w in $WEIGHTS; do
          echo "--dataset $ds --seed $s --ratio $r --evidence-weight $w" >> "$JOBS"
        done
      done
    done
  done
  rm -f "$CURSOR"; echo 1 > "$PASS"
  echo "$(wc -l < "$JOBS") jobs -> $JOBS"
}

# A job line may name its runner as "script.py|--flags"; without a prefix it is
# the evidence selector, so previously queued lines keep working unchanged.
runner_of() { case "$1" in *"|"*) echo "${1%%|*}";; *) echo run_evidence_selector.py;; esac; }
flags_of()  { case "$1" in *"|"*) echo "${1#*|}";;  *) echo "$1";; esac; }

result_path() {
  local line runner ds s r w head tag
  line=$(flags_of "$1"); runner=$(runner_of "$1")
  ds=$(sed -E 's/.*--dataset ([^ ]+).*/\1/' <<<"$line")
  s=$(sed -E 's/.*--seed ([^ ]+).*/\1/' <<<"$line")
  r=$(sed -E 's/.*--ratio ([^ ]+).*/\1/' <<<"$line")
  tag=""; grep -q -- "--tag " <<<"$line" && tag="__$(sed -E 's/.*--tag ([^ ]+).*/\1/' <<<"$line")"
  if [ "$runner" = "run_set_selection.py" ]; then
    echo "$ROOT/results/setsel/${ds}__r${r}${tag}__s${s}.json"
  elif [ "$runner" = "gate_quant_accuracy.py" ]; then
    echo "$ROOT/results/quant/accuracy/${ds}__r${r}__s${s}.json"
  elif [ "$runner" = "run_counterfactual_target.py" ]; then
    echo "$ROOT/results/cqeb/${ds}__r${r}__s${s}.json"
  else
    w=0.5; grep -q -- "--evidence-weight " <<<"$line" && \
      w=$(sed -E 's/.*--evidence-weight ([^ ]+).*/\1/' <<<"$line")
    head=ridge; grep -q -- "--evidence-head " <<<"$line" && \
      head=$(sed -E 's/.*--evidence-head ([^ ]+).*/\1/' <<<"$line")
    echo "$OUT/${ds}__r${r}__w${w}__${head}${tag}__s${s}.json"
  fi
}

fail_key() { echo "$FAILDIR/$(tr -c 'A-Za-z0-9_.-' '_' <<<"$1")"; }

work() {
  local gpu="$1" deadline="$2"
  [ -f "$CURSOR" ] || echo 0 > "$CURSOR"
  while true; do
    [ "$(date +%s)" -ge "$deadline" ] && { echo "[gpu$gpu] deadline"; break; }
    local line
    line=$(flock "$LOCK" bash -c "
      n=\$(cat '$CURSOR'); n=\$((n+1));
      l=\$(sed -n \"\${n}p\" '$JOBS');
      [ -n \"\$l\" ] && echo \$n > '$CURSOR';
      printf '%s' \"\$l\"")
    [ -z "$line" ] && { echo "[gpu$gpu] queue empty"; break; }

    local res; res=$(result_path "$line")
    [ -s "$res" ] && { echo "[gpu$gpu] SKIP $line"; continue; }
    local k; k=$(fail_key "$line")
    [ "$(cat "$k" 2>/dev/null || echo 0)" -ge "$MAX_FAILS" ] && \
      { echo "[gpu$gpu] BLACKLISTED $line"; continue; }

    local log="$OUT/logs/$(basename "${res%.json}").log"
    mkdir -p "$(dirname "$log")"
    echo "[gpu$gpu] START $line ($(date +%H:%M))"
    CUDA_VISIBLE_DEVICES="$gpu" $PY "$HERE/$(runner_of "$line")" $(flags_of "$line") \
      > "$log" 2>&1
    local rc=$?
    echo "[gpu$gpu] DONE($rc) $line ($(date +%H:%M))"
    if [ $rc -eq 0 ]; then rm -f "$k"; else
      echo $(( $(cat "$k" 2>/dev/null || echo 0) + 1 )) > "$k"; fi
    # keep the consolidated document current after every finished job
    $PY "$HERE/consolidate.py" >/dev/null 2>&1 || true
  done
}

supervise() {
  local gpu="$1" deadline="$2"
  local n_jobs; n_jobs=$(wc -l < "$JOBS")
  while [ "$(date +%s)" -lt "$deadline" ]; do
    work "$gpu" "$deadline"
    local n p; n=$(cat "$CURSOR" 2>/dev/null || echo 0); p=$(cat "$PASS" 2>/dev/null || echo 1)
    if [ "$n" -ge "$n_jobs" ]; then
      if [ "$p" -lt "$MAX_PASSES" ]; then
        flock "$LOCK" bash -c "echo 0 > '$CURSOR'; echo $((p+1)) > '$PASS'"
        echo "[gpu$gpu] drained -> pass $((p+1))"
      else
        echo "[gpu$gpu] drained after $p passes"; return 0
      fi
    fi
    sleep 60
  done
  echo "[gpu$gpu] deadline reached"
}

launch() {
  local hours="$1"; shift
  local deadline=$(( $(date +%s) + ${hours%%.*} * 3600 ))
  mkdir -p "$OUT/logs"
  local sup="$OUT/supervisor.log"
  $PY -c "import torch,transformers,cspkd" 2>&1 | tee -a "$sup"
  echo "== launch $(date) deadline=$(date -d @"$deadline") gpus=$* ==" >> "$sup"
  for g in "$@"; do
    nohup "$HERE/evidence_queue.sh" supervise "$g" "$deadline" >> "$sup" 2>&1 &
    echo "gpu$g supervisor pid $!"
  done
  echo "deadline: $(date -d @"$deadline")"
}

case "${1:-}" in
  build) build ;;
  work) work "$2" "$3" ;;
  supervise) supervise "$2" "$3" ;;
  launch) shift; launch "$@" ;;
  *) echo "usage: $0 build | launch <hours> <gpu>..." >&2; exit 2 ;;
esac
