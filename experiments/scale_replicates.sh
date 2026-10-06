#!/usr/bin/env bash
# Same-seed replicates at the enlarged evaluation size.
#
# At n_test=200 the harmful transition landed on 2-15 documents per cell, and
# five replicates of one configuration moved that count by a factor of three --
# which is why three of the six cells could not be judged either way. At
# n_test=2000 amazon returned 55 (W4) and 84 (W3) positives, so the same
# replicate design should now resolve gaps rather than absorb them.
#
# Seed stays at 42 throughout: the seed is held fixed precisely so the only
# thing varying between replicates is training nondeterminism.
#
# Waits for a genuinely free card rather than packing them, because the runs
# already in flight own most of the machine and other users share it.
set -u
cd /home/soeun/CSP-KD
source /home/soeun/anaconda3/etc/profile.d/conda.sh; conda activate pqclean
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/soeun/CSP-KD
LOGS=logs/scale; mkdir -p "$LOGS"
TOTAL=49140; REQ=${REQ_MB:-16000}
NTEST=${NTEST:-2000}

pick_gpu () {
  local g used free
  while :; do
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
               | awk -F', ' -v T=$TOTAL '{print T-$2, $1}' | sort -rn | awk '{print $2}'); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" | tr -d ' ')
      free=$((TOTAL - used))
      [ "$free" -ge "$REQ" ] && { echo "$g"; return; }
    done
    sleep 120
  done
}

DATASETS=${DATASETS:-"imdb newsgroups"}
REPS=${REPS:-"2 3 4 5"}
SHARD=${1:-0}; NSHARD=${2:-1}

i=0
for ds in $DATASETS; do
  for r in $REPS; do
    i=$((i+1))
    [ $(( (i-1) % NSHARD )) -ne "$SHARD" ] && continue
    out="results/t4_scale/run${r}"
    if [ -f "$out/${ds}__r0.3__s42.json" ]; then
      echo "[scale] $ds run$r SKIP(done)"; continue
    fi
    mkdir -p "$out"
    g=$(pick_gpu)
    echo "[scale] $ds run$r START gpu$g $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$g python experiments/run_decision_risk_gate.py \
      --dataset "$ds" --ratio 0.3 --seed 42 --bits 4,3 \
      --n-test "$NTEST" --n-docs "$NTEST" \
      --out "$out" > "$LOGS/${ds}_s42_run${r}.log" 2>&1
    echo "[scale] $ds run$r END rc=$? $(date +%H:%M:%S)"
  done
done
echo "[scale] shard $SHARD DONE $(date +%H:%M:%S)"
