#!/usr/bin/env bash
# Task 4: gate-predictor ablations for tab:gate, launched when a card frees.
#
# Adds the two cells the table is missing:
#   Q_margin_x_C   susceptibility from the margin alone, times consequence.
#                  If this matches Q_b x C then the gradient estimate is adding
#                  nothing and the quantization-specific half of the risk is
#                  really a property of the selection geometry.
#   capture@30     the fraction of harmful documents caught by supervising the
#                  top 30%. Random captures 0.30 in expectation, so that is the
#                  line every predictor has to clear.
# Corpus-macro harm prevalence comes out of the same run.
#
# The QA cells of task 4 are NOT covered: there is no span-extraction task layer
# in this repository, so they need the QA protocol built first.
#
# Polite: waits for a genuinely free card and runs one cell at a time. Other
# users share these GPUs and P0 has priority.
set -u
cd /home/soeun/CSP-KD
source /home/soeun/anaconda3/etc/profile.d/conda.sh; conda activate pqclean
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=results/t4_gate; LOGS=logs/t4; mkdir -p $OUT $LOGS
TOTAL=49140; REQ=${REQ_MB:-11000}

pick_gpu () {   # block until a card has REQ MB free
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

for ds in imdb newsgroups amazon; do
  log="$LOGS/${ds}.log"
  if grep -q "wrote" "$log" 2>/dev/null; then echo "[t4] $ds SKIP(done)"; continue; fi
  g=$(pick_gpu)
  echo "[t4] $ds START gpu$g $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$g python experiments/run_decision_risk_gate.py \
      --dataset "$ds" --ratio 0.3 --seed 42 --bits 4,3 \
      --out "$OUT" > "$log" 2>&1
  echo "[t4] $ds END rc=$? $(date +%H:%M:%S) :: $(grep -oE 'Q_x_C +AUROC [0-9.]+' "$log" | tail -1)"
done
echo "[t4] ALL DONE $(date +%H:%M:%S)"
