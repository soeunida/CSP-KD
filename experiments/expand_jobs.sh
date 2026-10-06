#!/usr/bin/env bash
# Append not-yet-run configurations to the queue, cheapest and most informative
# first. Called by the watchdog when the queue drains, so the GPUs never idle
# for lack of work.
#
# Additive and idempotent: a job whose result JSON exists is skipped by the
# runner anyway, and a line already present in jobs.txt is not duplicated.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
JOBS="$ROOT/results/parallel/jobs.txt"
LOCK="$JOBS.lock"

DSETS_MAIN="ag_news amazon imdb newsgroups mnli mrpc sst2"
DSETS_PRUNABLE="imdb newsgroups amazon"
# Extra seeds beyond the paper's 42/123/456. The queue must not run dry during
# an unattended run: when every tier is exhausted the watchdog resets the cursor
# and the supervisors would spin over an all-finished list, idling the GPUs.
# More seeds are also the single most useful thing to spend spare GPU on, since
# every judgement here is currently gated on n=1 cells.
SEEDS_EXTRA="${SEEDS_EXTRA:-789 1011 1213 1415}"

add() {   # append a job line unless it is already queued
  grep -qxF "$1" "$JOBS" 2>/dev/null || echo "$1"
}

{
  # --- Tier 1: finish the seed coverage the tables need -------------------
  for seed in 42 123 456; do
    for ds in $DSETS_PRUNABLE; do
      for r in 0.3 0.5 0.7 0.9; do
        add "run_retention_sweep.py|--dataset $ds --ratio $r --seed $seed"
      done
    done
  done

  # --- Tier 2: does the fusion result depend on the teacher set? ----------
  # If entropy weighting only helps for one particular trio, that is a fact the
  # paper needs to state rather than a general claim.
  for seed in 42 123 456; do
    for ds in $DSETS_MAIN; do
      add "run_supervision_ablation.py|--dataset $ds --seed $seed --teachers bert-base-uncased,distilbert-base-uncased"
      add "run_supervision_ablation.py|--dataset $ds --seed $seed --teachers bert-base-uncased,roberta-base,distilroberta-base"
    done
  done

  # --- Tier 3: temperature, the one distillation knob the draft never sets -
  for ds in $DSETS_MAIN; do
    for tau in 1.0 4.0; do
      add "run_supervision_ablation.py|--dataset $ds --seed 42 --tau $tau"
    done
  done

  # --- Tier 4: student capacity. The draft claims 4L and 6L students; a
  #     smaller student is where distillation should matter most.
  for seed in 42 123; do
    for ds in $DSETS_MAIN; do
      add "run_supervision_ablation.py|--dataset $ds --seed $seed --student google/bert_uncased_L-4_H-512_A-8"
    done
  done

  # --- Tier 5: the remaining baseline-table cells -------------------------
  for seed in 42 123 456; do
    for ds in $DSETS_MAIN; do
      for m in bert-large-uncased google/bert_uncased_L-4_H-512_A-8; do
        add "run_teacher_baseline.py|--dataset $ds --model $m --seed $seed --train-size paper"
      done
    done
  done

  # --- Tier 6: schedule / PruneDiff attribution across ratios ---------------
  for seed in 42 123 456; do
    for ds in $DSETS_PRUNABLE; do
      for r in 0.3 0.5 0.7; do
        add "run_prunediff_ablation.py|--dataset $ds --ratio $r --seed $seed"
      done
    done
  done

  # --- Tier 7: extra seeds. Deepest tier: everything above is worth more per
  #     GPU-hour, but this never exhausts, so the cards always have work.
  for seed in $SEEDS_EXTRA; do
    for ds in $DSETS_PRUNABLE; do
      for r in 0.3 0.5 0.7; do
        add "run_retention_sweep.py|--dataset $ds --ratio $r --seed $seed"
        add "run_prunediff_ablation.py|--dataset $ds --ratio $r --seed $seed"
      done
    done
    for ds in $DSETS_MAIN; do
      add "run_supervision_ablation.py|--dataset $ds --seed $seed"
      for m in bert-base-uncased distilbert-base-uncased roberta-base; do
        add "run_teacher_baseline.py|--dataset $ds --model $m --seed $seed --train-size paper"
      done
    done
  done
} | flock "$LOCK" tee -a "$JOBS" > /dev/null

echo "$(date +%H:%M) jobs.txt now $(wc -l < "$JOBS") lines"
