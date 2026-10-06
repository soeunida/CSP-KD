#!/usr/bin/env bash
# Watchdog: keep a supervisor alive on every target GPU, indefinitely.
#
#   nohup ./keep_busy.sh 0 1 2 3 > results/parallel/watchdog.log 2>&1 &
#
# The queue's own supervisors exit when the job list drains or their deadline
# passes. This loop notices an idle GPU and starts a new supervisor on it, so a
# drained queue turns into "rebuild with more work" instead of an idle card.
#
# It never touches other users' processes: it only counts our own supervisors,
# and the queue itself waits for free memory rather than making room.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PAR="$ROOT/results/parallel"
GPUS=("$@")
[ ${#GPUS[@]} -eq 0 ] && { echo "usage: $0 <gpu>..." >&2; exit 2; }

HOURS="${WATCHDOG_HOURS:-6}"        # deadline handed to each new supervisor
INTERVAL="${WATCHDOG_INTERVAL:-180}"
STOP="$PAR/watchdog.stop"           # `touch` this file to end the watchdog

mkdir -p "$PAR"
echo "== watchdog start $(date) gpus=${GPUS[*]} =="

while [ ! -f "$STOP" ]; do
  # Rebuild+extend the job list when every job is done, so the cards never idle
  # for lack of work. expand_jobs.sh is additive: it appends configurations that
  # have no result yet and leaves finished ones alone.
  cursor=$(cat "$PAR/jobs.txt.cursor" 2>/dev/null || echo 0)
  total=$(wc -l < "$PAR/jobs.txt" 2>/dev/null || echo 0)
  if [ "$total" -gt 0 ] && [ "$cursor" -ge "$total" ]; then
    if [ -x "$HERE/expand_jobs.sh" ]; then
      echo "[watchdog] queue drained ($cursor/$total) -> expanding ($(date +%H:%M))"
      "$HERE/expand_jobs.sh" >> "$PAR/expand.log" 2>&1 || true
      flock "$PAR/jobs.txt.lock" bash -c "echo 0 > '$PAR/jobs.txt.cursor'"
    fi
  fi

  for gpu in "${GPUS[@]}"; do
    # Count rather than test: a transient pgrep miss already produced a second
    # supervisor on three cards, and an unattended run would keep stacking them
    # until the GPU OOMs. Two concurrent jobs per card is fine on 49 GB; more is
    # not, so this is a hard ceiling rather than a presence check.
    # Count via ps, not `pgrep -fc`: pgrep -f also matches this watchdog's own
    # command line, and on no match it prints 0 *and* exits 1, so a `|| echo 0`
    # fallback silently produced a two-line value that fails numeric comparison.
    n=$(ps -eo args | grep -c "[q]ueue\.sh supervise $gpu ")
    if [ "$n" -lt "${MAX_SUPERVISORS_PER_GPU:-4}" ]; then
      echo "[watchdog] gpu$gpu has $n supervisor(s) -> starting one ($(date +%H:%M))"
      deadline=$(( $(date +%s) + HOURS * 3600 ))
      nohup "$HERE/queue.sh" supervise "$gpu" "$deadline" >> "$PAR/supervisor.log" 2>&1 &
      sleep 5
    fi
  done
  sleep "$INTERVAL"
done

echo "== watchdog stopped $(date) (found $STOP) =="
