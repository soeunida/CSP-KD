#!/usr/bin/env bash
# Task 2: seed repeats for the gate-predictor table.
#
# Every predictor ranking in results/t4_gate/ currently rests on one seed and
# 5-15 harmful positives per cell, which is not enough to separate the contrasts
# the paper turns on -- in particular Q_b x C against n_sentences x C, whose
# single-seed gap ran 0.006-0.054 across the four cells measured. Seeds 123 and
# 456 join the existing 42 so the comparison can be made paired-by-document
# within a seed and then aggregated, rather than read off one draw.
#
# Only the seed varies: ratio, bits and document count match the s42 runs
# already on disk, so all three seeds pool.
set -u
cd /home/soeun/CSP-KD
source /home/soeun/anaconda3/etc/profile.d/conda.sh; conda activate pqclean
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/soeun/CSP-KD
OUT=results/t4_gate; LOGS=logs/t2; mkdir -p "$OUT" "$LOGS"

GPU=${1:?gpu}; SHARD=${2:-0}; NSHARD=${3:-1}

i=0
for ds in imdb newsgroups amazon; do
  for seed in 123 456; do
    i=$((i+1))
    [ $(( (i-1) % NSHARD )) -ne "$SHARD" ] && continue
    tag="${ds}__s${seed}"
    # resume: skip only a cell that carries the per-document dump. A file
    # written before the dump was added has the aggregate AUROCs but nothing
    # the paired bootstrap can use, so "the file exists" is not "the cell is
    # done" -- that guard would silently leave the seed out of the interval.
    if python - "$OUT/${ds}__r0.3__s${seed}.json" <<'PY'
import json, sys
try:
    sys.exit(0 if json.load(open(sys.argv[1])).get("E2_per_document") else 1)
except Exception:
    sys.exit(1)
PY
    then
      echo "[t2] $tag SKIP(done, has dump)"; continue
    fi
    echo "[t2] $tag START gpu$GPU $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$GPU python experiments/run_decision_risk_gate.py \
      --dataset "$ds" --ratio 0.3 --seed "$seed" --bits 4,3 \
      --out "$OUT" > "$LOGS/${tag}.log" 2>&1
    echo "[t2] $tag END rc=$? $(date +%H:%M:%S)"
  done
done
echo "[t2] shard $SHARD DONE $(date +%H:%M:%S)"
