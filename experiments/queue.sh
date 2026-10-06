#!/usr/bin/env bash
# GPU work queue for the parallel CSP-KD experiments.
#
#   ./queue.sh build                 # (re)write the job list
#   ./queue.sh launch <HOURS> 0 1 2 3
#   ./queue.sh status
#
# One line per job; `work` pops lines under flock, so N GPUs drain one shared
# queue with no scheduler. Resumable: a job whose result JSON exists is skipped
# instantly, so a restart never redoes finished work.
#
# Hardening carried over from a previous project where each of these cost real
# time:
#   * env-prefix: a quoted array used as an assignment prefix makes bash treat
#     `FOO=1` as a command name -> exit 127 on every job, silently, because
#     "done" was decided purely from the result file. Always launch via `env`.
#   * blacklist, but never count OOM: an out-of-memory failure is about GPU
#     contention, not about the job, and blacklisting it loses real work.
#   * never hold the global lock across an unbounded wait: serialise the job
#     *start*, not the wait for free memory, or one busy GPU stalls every queue.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="${CSPKD_PYTHON:-/home/soeun/anaconda3/envs/pqclean/bin/python}"
JOBS="$ROOT/results/parallel/jobs.txt"
CURSOR="$JOBS.cursor"
LOCK="$JOBS.lock"
STARTLOCK="$JOBS.start.lock"
PASS="$ROOT/results/parallel/.pass"
FAILDIR="$ROOT/results/parallel/.fails"
SUP="$ROOT/results/parallel/supervisor.log"
MAX_FAILS=${MAX_FAILS:-2}
MAX_PASSES=${MAX_PASSES:-3}
NEED_MB=${NEED_MB:-11000}       # a 110M encoder + AdamW at bs16 fits well under this
MEM_WAIT=${MEM_WAIT:-900}       # give up waiting for memory after this many seconds

SEEDS="${SEEDS:-42 123 456}"
# Datasets that are actually cached locally; the rest need a download and are
# added by `build_extra` so a network failure cannot stall the main queue.
DSETS_MAIN="${DSETS_MAIN:-ag_news amazon imdb newsgroups mnli mrpc sst2}"
# Sentence-level pruning only has something to remove on multi-sentence corpora
# (measured in results/prunability_audit.json): >= 5 sentences/doc on average.
DSETS_PRUNABLE="${DSETS_PRUNABLE:-imdb newsgroups amazon}"
E1_MODELS="${E1_MODELS:-bert-base-uncased distilbert-base-uncased roberta-base distilroberta-base}"

# Interleave the three experiment families round-robin instead of running E1 to
# completion first. Sequential order left E2/E3 with zero results for hours,
# which is the wrong shape for a queue whose purpose is to answer three
# questions: partial coverage of all three beats full coverage of one.
interleave() {
  local -a a b c
  mapfile -t a < <(grep "^run_teacher_baseline.py" "$1")
  mapfile -t b < <(grep "^run_supervision_ablation.py" "$1")
  mapfile -t c < <(grep "^run_retention_sweep.py" "$1")
  local i=0 j=0 k=0
  while [ $i -lt ${#a[@]} ] || [ $j -lt ${#b[@]} ] || [ $k -lt ${#c[@]} ]; do
    # 2 baseline cells (seconds each) per 1 of the slower families
    for _ in 1 2; do [ $i -lt ${#a[@]} ] && { echo "${a[$i]}"; i=$((i+1)); }; done
    [ $j -lt ${#b[@]} ] && { echo "${b[$j]}"; j=$((j+1)); }
    [ $k -lt ${#c[@]} ] && { echo "${c[$k]}"; k=$((k+1)); }
  done
}

build() {
  mkdir -p "$(dirname "$JOBS")"
  {
    # --- E1: baseline-table reproducibility. Ordered cheap-first so the
    #     decisive comparison (paper subset vs published claim) lands early.
    for seed in $SEEDS; do
      for ds in $DSETS_MAIN; do
        for m in $E1_MODELS; do
          echo "run_teacher_baseline.py|--dataset $ds --model $m --seed $seed --train-size paper"
        done
      done
    done
    # --- E2: supervision fusion, pruning switched off
    for seed in $SEEDS; do
      for ds in $DSETS_MAIN; do
        echo "run_supervision_ablation.py|--dataset $ds --seed $seed"
      done
    done
    # --- E3: matched-budget selection-rule comparison, prunable corpora only
    for seed in $SEEDS; do
      for ds in $DSETS_PRUNABLE; do
        for r in 0.3 0.5 0.7; do
          echo "run_retention_sweep.py|--dataset $ds --ratio $r --seed $seed"
        done
      done
    done
    # --- E1b: what full-data training gives, for the cells whose published
    #     numbers the draft quotes. Last because it is the most expensive.
    for ds in $DSETS_MAIN; do
      for m in bert-base-uncased distilbert-base-uncased; do
        echo "run_teacher_baseline.py|--dataset $ds --model $m --seed 42 --train-size full"
      done
    done
  } > "$JOBS.raw"
  interleave "$JOBS.raw" > "$JOBS"
  rm -f "$JOBS.raw"
  rm -f "$CURSOR"
  echo "$(wc -l < "$JOBS") jobs (interleaved) -> $JOBS"
}

fail_key() { echo "$FAILDIR/$(echo "$1" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-150)"; }

record_outcome() {
  local job="$1" rc="$2" gpu="$3" log="$4" k n
  mkdir -p "$FAILDIR"
  k="$(fail_key "$job")"
  if [ "$rc" -eq 0 ]; then
    rm -f "$k"; return
  fi
  # An OOM is contention, not a broken job: retry it rather than blacklisting.
  if grep -qiE "out of memory|CUDA out of memory" "$log" 2>/dev/null; then
    echo "[gpu$gpu] OOM (not counted) $job"; return
  fi
  n=$(( $(cat "$k" 2>/dev/null || echo 0) + 1 ))
  echo "$n" > "$k"
  echo "[gpu$gpu] FAIL($rc) $job (consecutive=$n/$MAX_FAILS)"
  [ "$n" -ge "$MAX_FAILS" ] && echo "[gpu$gpu] BLACKLIST $job"
  return 0
}

is_blacklisted() {
  [ "$(cat "$(fail_key "$1")" 2>/dev/null || echo 0)" -ge "$MAX_FAILS" ]
}

free_mb() {
  nvidia-smi --id="$1" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || echo 0
}

# Wait for room on the GPU *outside* any lock. Other users share these cards and
# must not be disturbed, so we wait for headroom rather than making room.
wait_for_mem() {
  local gpu="$1" waited=0
  while [ "$(free_mb "$gpu")" -lt "$NEED_MB" ]; do
    [ "$waited" -ge "$MEM_WAIT" ] && return 1
    sleep 30; waited=$((waited + 30))
  done
  return 0
}

smoke() {
  if ! $PY -c "import torch, transformers, datasets, sklearn, networkx, community" 2>&1; then
    echo "!! SMOKE FAILED for $PY -- refusing to launch" >&2
    return 1
  fi
  $PY -c "import torch,transformers;print('smoke ok: torch',torch.__version__,'tf',transformers.__version__)"
}

work() {
  local gpu="$1" deadline="$2"
  [ -f "$CURSOR" ] || echo 0 > "$CURSOR"
  while true; do
    [ "$(date +%s)" -ge "$deadline" ] && { echo "[gpu$gpu] deadline, stopping"; break; }
    local line
    line=$(flock "$LOCK" bash -c "
      n=\$(cat '$CURSOR'); n=\$((n+1));
      l=\$(sed -n \"\${n}p\" '$JOBS');
      if [ -n \"\$l\" ]; then echo \$n > '$CURSOR'; fi;
      printf '%s' \"\$l\"")
    [ -z "$line" ] && { echo "[gpu$gpu] queue empty"; break; }

    local script rest
    script="${line%%|*}"; rest="${line#*|}"
    if is_blacklisted "$line"; then
      echo "[gpu$gpu] SKIP (blacklisted) $line"; continue
    fi

    local stem log
    stem="$(echo "$script $rest" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-120)"
    log="$ROOT/results/parallel/logs/${stem}.log"
    mkdir -p "$(dirname "$log")"

    # Wait for headroom outside the lock, then take the lock only to launch, so
    # two GPUs never start a heavy job in the same instant.
    if ! wait_for_mem "$gpu"; then
      echo "[gpu$gpu] no memory after ${MEM_WAIT}s, requeueing: $line"
      continue
    fi
    echo "[gpu$gpu] START $script $rest ($(date +%H:%M))"
    flock "$STARTLOCK" sleep 3
    # shellcheck disable=SC2086
    # Cap CPU threads. torch defaults to one thread per core (128 here) and the
    # head-fitting stages run thousands of tiny per-document steps, so several
    # concurrent jobs each spawning 260 threads drove load average past 800 and
    # made a one-minute fit take over an hour. Small tensors gain nothing from
    # threading; the contention is pure loss, and it also lands on other users.
    env CUDA_VISIBLE_DEVICES="$gpu" TOKENIZERS_PARALLELISM=false \
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
        NUMEXPR_NUM_THREADS=4 TORCH_NUM_THREADS=4 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY "$HERE/$script" $rest >> "$log" 2>&1
    local rc=$?
    echo "[gpu$gpu] DONE($rc) $script $rest ($(date +%H:%M))"
    record_outcome "$line" "$rc" "$gpu" "$log"
    # Fold every new result into the findings document as it lands, so the
    # write-up tracks the evidence instead of being reconstructed at the end.
    $PY "$HERE/update_findings.py" >> "$ROOT/results/parallel/findings.log" 2>&1 || true
  done
}

supervise() {
  local gpu="$1" deadline="$2"
  local njobs; njobs=$(wc -l < "$JOBS")
  while [ "$(date +%s)" -lt "$deadline" ]; do
    work "$gpu" "$deadline"
    local n p
    n=$(cat "$CURSOR" 2>/dev/null || echo 0)
    p=$(cat "$PASS" 2>/dev/null || echo 1)
    if [ "$n" -ge "$njobs" ]; then
      if [ "$p" -lt "$MAX_PASSES" ]; then
        flock "$LOCK" bash -c "echo 0 > '$CURSOR'; echo $((p + 1)) > '$PASS'"
        echo "[gpu$gpu] drained -> retry pass $((p + 1)) ($(date +%H:%M))"
      else
        echo "[gpu$gpu] drained after $p passes, exiting ($(date +%H:%M))"; return 0
      fi
    fi
    sleep 30
  done
  echo "[gpu$gpu] deadline reached ($(date))"
}

launch() {
  local hours="$1"; shift
  local deadline=$(( $(date +%s) + ${hours%%.*} * 3600 ))
  mkdir -p "$ROOT/results/parallel/logs"
  [ -s "$JOBS" ] || build
  smoke | tee -a "$SUP" || return 1
  echo "== launch $(date) deadline=$(date -d @"$deadline") gpus=$* ==" >> "$SUP"
  echo 1 > "$PASS"
  rm -rf "$FAILDIR"
  for gpu in "$@"; do
    nohup "$HERE/queue.sh" supervise "$gpu" "$deadline" >> "$SUP" 2>&1 &
    echo "supervisor gpu$gpu: pid $!"
  done
  echo "deadline: $(date -d @"$deadline")"
}

status() {
  local n total
  n=$(cat "$CURSOR" 2>/dev/null || echo 0); total=$(wc -l < "$JOBS" 2>/dev/null || echo 0)
  echo "cursor $n / $total   pass $(cat "$PASS" 2>/dev/null || echo -)"
  for d in e1_baseline e2_supervision e3_retention; do
    printf "  %-16s %s json\n" "$d" "$(ls "$ROOT/results/parallel/$d"/*.json 2>/dev/null | wc -l)"
  done
  echo "  blacklisted: $(ls "$FAILDIR" 2>/dev/null | wc -l)"
  echo "  running    : $(pgrep -fc "queue.sh supervise" 2>/dev/null || echo 0) supervisors"
  tail -5 "$SUP" 2>/dev/null
}

case "${1:-}" in
  build)     build ;;
  work)      work "$2" "$3" ;;
  supervise) supervise "$2" "$3" ;;
  launch)    shift; launch "$@" ;;
  status)    status ;;
  *) echo "usage: $0 build | launch <hours> <gpu>... | status" >&2; exit 2 ;;
esac
