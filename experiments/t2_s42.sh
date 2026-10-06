#!/usr/bin/env bash
# Re-run the seed-42 gate cells so all three seeds carry the per-document dump.
#
# The s42 results predate the dump: their aggregate AUROCs are on disk but the
# paired bootstrap cannot use them, which would quietly reduce the interval to
# two seeds. The run is deterministic given the seed, so the aggregate numbers
# should come back identical -- the copies under results/t4_gate/pre_dump/ are
# kept precisely so that can be checked rather than assumed.
#
# Runs one cell at a time on whichever card is genuinely free, because the
# seed-123/456 queue is already occupying four of them.
set -u
cd /home/soeun/CSP-KD
source /home/soeun/anaconda3/etc/profile.d/conda.sh; conda activate pqclean
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/soeun/CSP-KD
OUT=results/t4_gate; LOGS=logs/t2; mkdir -p "$OUT" "$LOGS"
TOTAL=49140; REQ=${REQ_MB:-15000}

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
  tag="${ds}__s42"
  if python - "$OUT/${ds}__r0.3__s42.json" <<'PY'
import json, sys
try:
    sys.exit(0 if json.load(open(sys.argv[1])).get("E2_per_document") else 1)
except Exception:
    sys.exit(1)
PY
  then
    echo "[s42] $tag SKIP(done, has dump)"; continue
  fi
  g=$(pick_gpu)
  echo "[s42] $tag START gpu$g $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$g python experiments/run_decision_risk_gate.py \
    --dataset "$ds" --ratio 0.3 --seed 42 --bits 4,3 \
    --out "$OUT" > "$LOGS/${tag}.log" 2>&1
  echo "[s42] $tag END rc=$? $(date +%H:%M:%S)"
done
echo "[s42] DONE $(date +%H:%M:%S)"
