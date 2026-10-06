# CSP-KD reproduction — four-arm baseline

Independent reimplementation. Teachers are BERT-base + RoBERTa-base trained on a larger disjoint pool; the student is DistilBERT. Arms trained on pruned inputs are **evaluated on pruned inputs**, which is the configuration the efficiency claim refers to.

| dataset | seeds | arm | accuracy | macro-F1 | eval input | PruneDiff |
|---|---:|---|---:|---:|---|---:|
| amazon | 3 | Baseline (hard, full) | 91.73±0.79 | 91.73±0.78 | full | 0.1471 |
| amazon | 3 | KD only (full) | 91.56±0.70 | 91.55±0.70 | full | 0.1952 |
| amazon | 3 | Prune only (pruned) | 90.04±2.18 | 90.04±2.18 | pruned | 0.1608 |
| amazon | 3 | CSP-KD (pruned) | 91.11±1.38 | 91.11±1.38 | pruned | 0.1648 |
| imdb | 3 | Baseline (hard, full) | 90.27±2.00 | 90.26±1.99 | full | 0.2357 |
| imdb | 3 | KD only (full) | 90.27±1.61 | 90.26±1.61 | full | 0.2729 |
| imdb | 3 | Prune only (pruned) | 91.07±1.32 | 91.06±1.33 | pruned | 0.2329 |
| imdb | 3 | CSP-KD (pruned) | 91.07±2.00 | 91.04±2.03 | pruned | 0.2385 |
| newsgroups | 1 | Baseline (hard, full) | 64.09±0.00 | 61.25±0.00 | full | 0.1605 |
| newsgroups | 1 | KD only (full) | 64.09±0.00 | 61.36±0.00 | full | 0.1778 |
| newsgroups | 1 | Prune only (pruned) | 60.08±0.00 | 57.78±0.00 | pruned | 0.1580 |
| newsgroups | 1 | CSP-KD (pruned) | 60.48±0.00 | 58.02±0.00 | pruned | 0.1383 |

## Deltas (percentage points, vs. the arm above the comparison)

| dataset | KD − Baseline | Prune − Baseline | CSP-KD − KD | CSP-KD − Prune |
|---|---:|---:|---:|---:|
| amazon | -0.18 | -1.69 | -0.44 | +1.07 |
| imdb | +0.00 | +0.80 | +0.80 | +0.00 |
| newsgroups | +0.00 | -4.01 | -3.60 | +0.40 |

## Pruning actually achieved vs. claimed

| dataset | sentences kept | tokens full → pruned | measured prune % | paper prune % | teacher disagreement |
|---|---:|---:|---:|---:|---:|
| amazon | 0.707 | 104 → 78 | **25.1%** | 24.6% | 0.1825 |
| imdb | 0.709 | 306 → 230 | **24.7%** | 39.7% | 0.2348 |
| newsgroups | 0.722 | 249 → 158 | **36.6%** | 35.2% | 0.3202 |

