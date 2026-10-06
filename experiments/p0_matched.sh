#!/usr/bin/env bash
# P0: coverage-matched random / difficulty baselines against the risk gates.
#
# The claim under test is "at a matched teacher budget, gating by decision risk
# beats gating by chance or by difficulty". Matching on document COUNT does not
# test it: the selection criteria correlate with document length, and a
# count-matched run came out at 18.3% (difficulty) to 39.6% (consequence) of
# teacher tokens for the same 30% of documents. Every arm here is matched on
# teacher TOKENS (--match tokens, the default), which held to 0.60 pp spread at
# 200 documents; the realised spread is recorded per arm in every result file so
# the match is auditable rather than assumed.
#
# If random or difficulty comes within the 0.9 pp harm reproduction floor of the
# risk gates, the paper's claim narrows to "beats the consequence gate at matched
# coverage" — that decision is what this queue exists to inform.
set -u
cd /home/soeun/CSP-KD
source /home/soeun/anaconda3/etc/profile.d/conda.sh; conda activate pqclean
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=results/p0_matched; LOGS=logs/p0; mkdir -p $OUT $LOGS

GPU=${1:?gpu}; SHARD=${2:-0}; NSHARD=${3:-1}
ARMS=qat,uniform_kd,random_gate,difficulty_gate,C_gate,Q_gate

i=0
for ds in imdb newsgroups amazon; do
  for bits in 4 3; do
    for seed in 42 123 456; do
      i=$((i+1))
      [ $(( (i-1) % NSHARD )) -ne "$SHARD" ] && continue
      tag="${ds}__w${bits}__s${seed}"
      log="$LOGS/${tag}.log"
      # resume: a finished cell writes its json, so skip it on restart
      if ls $OUT/${ds}__w${bits}__r0.3__g0.3__s${seed}*.json >/dev/null 2>&1; then
        echo "[p0] $tag SKIP(done)"; continue
      fi
      echo "[p0] $tag START gpu$GPU $(date +%H:%M:%S)"
      CUDA_VISIBLE_DEVICES=$GPU python experiments/run_dcqd_train.py \
        --dataset "$ds" --bits "$bits" --ratio 0.3 --gate-frac 0.3 --seed "$seed" \
        --arms "$ARMS" --match tokens --out "$OUT" > "$log" 2>&1
      echo "[p0] $tag END rc=$? $(date +%H:%M:%S) :: $(grep -oE 'harmful [0-9.]+%' "$log" | tr '\n' ' ')"
    done
  done
done
echo "[p0] shard $SHARD DONE $(date +%H:%M:%S)"
