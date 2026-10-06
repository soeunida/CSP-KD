#!/usr/bin/env bash
# Reproduction-noise floor for the remaining corpora.
#
# imdb already has five same-seed replicates and they moved a lot: harmful
# counts spanned 2-8 at W4 and AUROCs moved by up to 0.31, so a predictor gap
# smaller than that is not readable off a single run. newsgroups and amazon have
# one replicate each, which means their cells in the gate table currently have
# no floor to be judged against -- including the three cells where Q_b x C beat
# n_sentences x C, the contrast the method rests on.
#
# Same seed every time, on purpose: the seed is held fixed so the only thing
# varying is training nondeterminism, which is the quantity being measured. That
# is a different question from the seed-to-seed spread already on disk.
#
# Replicates land in results/t4_gate/run<N>/ so they never overwrite the cells
# the paired-CI analysis reads.
set -u
cd /home/soeun/CSP-KD
source /home/soeun/anaconda3/etc/profile.d/conda.sh; conda activate pqclean
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/soeun/CSP-KD
LOGS=logs/t2; mkdir -p "$LOGS"

GPU=${1:?gpu}; SHARD=${2:-0}; NSHARD=${3:-1}
DATASETS=${DATASETS:-"newsgroups amazon"}
REPS=${REPS:-"2 3 4 5"}

i=0
for ds in $DATASETS; do
  for r in $REPS; do
    i=$((i+1))
    [ $(( (i-1) % NSHARD )) -ne "$SHARD" ] && continue
    out="results/t4_gate/run${r}"
    dest="$out/${ds}__r0.3__s42.json"
    if [ -f "$dest" ]; then echo "[rep] $ds run$r SKIP(done)"; continue; fi
    mkdir -p "$out"
    echo "[rep] $ds run$r START gpu$GPU $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$GPU python experiments/run_decision_risk_gate.py \
      --dataset "$ds" --ratio 0.3 --seed 42 --bits 4,3 \
      --out "$out" > "$LOGS/${ds}_s42_run${r}.log" 2>&1
    echo "[rep] $ds run$r END rc=$? $(date +%H:%M:%S)"
  done
done
echo "[rep] shard $SHARD DONE $(date +%H:%M:%S)"
