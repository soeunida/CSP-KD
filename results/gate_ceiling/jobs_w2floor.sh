#!/usr/bin/env bash
# W2 reproduction floor: §33 reports a W2 effect with no noise scale to judge
# it against, which makes the row unadjudicable. Same protocol as §29 — one
# configuration repeated, only training nondeterminism varies.
set -u
PY=/home/soeun/anaconda3/envs/pqclean/bin/python
cd /home/soeun/CSP-KD
i=0
for ds in imdb amazon newsgroups; do
  gpu=$((i % 4)); i=$((i+1))
  out=results/parallel/e27_transition_floor/${ds}__r0.3__w2__s42.json
  [ -f "$out" ] && continue
  env CUDA_VISIBLE_DEVICES=$gpu TOKENIZERS_PARALLELISM=false \
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      NUMEXPR_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY experiments/run_repro_floor.py --dataset $ds --ratio 0.3 --bits 2 \
      --outdir results/parallel/e27_transition_floor \
      > results/parallel/e27_transition_floor/${ds}__r0.3__w2__s42.log 2>&1 &
done
wait
