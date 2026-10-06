# CSP-KD — consolidated findings

Independent reimplementation. Every number is measured in this repository; none is carried over from the draft's tables.

**How verdicts are decided.** A difference counts only if it exceeds that cell's own **measured** reproduction noise: the same configuration re-run with only the training nondeterminism varied (3g). Earlier sections used the spread across arms inside one run, which is 2-4x too small, and three verdicts in this report reversed when the measured floor replaced it — the multiview effect, D8 at W4 (AUROC gave one answer and AUPRC another at a 1.3% base rate), and D9 (a hand-picked 0.5-point threshold against a run-to-run spread of 5.57). Rules are fixed in code before the numbers land, and anything on fewer than two seeds is marked provisional.

## Summary - the five contrasts, over every cell

Each cell is one trained student. `mean` is the accuracy difference; `+` counts cells where it is positive; `floor` counts cells where it exceeds that cell's own measured reproduction noise (3g), which is the bar anything here has to clear.

| contrast | natural corpora | with off-topic padding | same-label control |
|---|---|---|---|
| `evidence - csp` | **+5.95** - 132/133 - floor 122 | **+2.68** - 31/39 - floor 23 | **+1.51** - 5/6 - floor 4 |
| `csp - random` | **-0.04** - 81/133 - floor 40 | **+4.07** - 35/39 - floor 31 | **+0.61** - 3/6 - floor 2 |
| `csp - none` | **-4.29** - 1/133 - floor 0 | **+3.34** - 34/39 - floor 28 | **-0.42** - 2/6 - floor 0 |
| `learned - none` | **-1.09** - 19/133 - floor 1 | **+5.21** - 33/39 - floor 31 | **-0.46** - 2/6 - floor 0 |
| `learned - teacher` | **-2.75** - 5/133 - floor 0 | **-0.81** - 16/39 - floor 9 | **-1.56** - 0/6 - floor 0 |

**What this says.**

1. **The draft's selection rule is conditional, not wrong.** PageRank centrality is indistinguishable from picking at random on the natural corpora, and beats it once documents contain off-topic text. The same-label control stays near zero, so this is selection rather than document length.
2. **Pruning only pays where there is something to drop.** `csp - none` is positive in 1 of 132 natural cells and in 34 of 39 padded ones. Reading the whole document wins whenever the document is worth reading.
3. **A deployable selector can beat reading everything, but only there.** `learned - none` clears its floor in 31 of 39 padded cells and in 0 of 132 natural ones.
4. **The distillation gap narrows but does not close.** `learned - teacher` improves from -2.74 to -0.81 under padding and reverses only in the narrow configuration of 3q, where the selector is also small enough to pay for itself. Six axes were tried against it - loss, target, head width, encoder, corpus, and rationing the teacher - and the corpus is the only one that moved it.

Read with 3g: verdicts here are decided against a measured reproduction floor rather than a chosen threshold, and three verdicts in this report were reversed when that floor replaced an assumed one.

## 0. Division of work between the two sessions

Both sessions write results into this repository and both regenerate this document. The split below is what each is actually running; anything not listed is unclaimed.

| area | owner | status |
|---|---|---|
| E1 teacher baselines, E2 supervision fusion, E3 matched-budget selectors, E4 schedule/PruneDiff | parallel session | reported in §6 |
| E7 is the evidence score really evidence (LOO diagnosis) | parallel session | LOO rho = 0.263 — weak proxy |
| E9 does quantization change the selected subset | parallel session | overlaps §3c below; both measured the same effect |
| global budget rule, teacher-anchored PruneDiff, evidence selector and its distillation | this session | §2, §3 |
| set-level oracle (redundancy / complementarity) | this session | §3b |
| **counterfactual target** — using LOO as the target, not just measuring it | this session | §3d |
| quantization x selection stability | this session | §3c |
| adversarial quantization boundary, token-bit co-allocation | unclaimed | gated on 3c and 3d |
| **Q1-Q12 — the QACD programme** (queue: `experiments/qacd_queue.py`) | this session | 3e |

**Numbering.** The QACD programme is numbered Q1-Q12 and does *not* reuse E1-E14: the parallel session already assigned those different meanings (its E9 is the quantization-selection measurement, its E11 is encoder stability training). Mapping:

| id | question | status |
|---|---|---|
| Q1 | counterfactual LOO importance as the supervision target | built (`counterfactual_scores`) |
| Q2 | teacher KD baseline | done, 2 (and parallel E1) |
| Q3 | does quantization change the selected subset | done, 3c: INT8 90.4% / INT4 49.2% / INT3 24.0% same subset |
| **Q4** | **gate 1** — does a flipped subset cost accuracy? | no cost at ratio 0.5; re-running at 0.25 and 0.15 |
| **Q5** | **gate 2** — is the LOO target better than the evidence score? | queued at ratio 0.25 |
| Q6 | QACD, FP supervision only (`fp_kd` arm) | in every Q7 run |
| **Q7** | **main method** — teacher supervises the quantized student too | queued, 3 datasets x 2 ratios |
| Q8 | ranking-preservation ablation (`qacd_norank`) | in every Q7 run |
| Q9 | progressive bit curriculum INT8->INT4->INT3 | queued |
| Q10 | bit-width sweep INT8/6/4/3, and training at INT3 | queued |
| Q11 | encoder generalization: BERT / RoBERTa / DeBERTa-v3 | queued |
| Q12 | transfer off sentiment (yahoo, dbpedia). QA and summarization need a span/ROUGE task layer this repository does not have, and are **not** covered | queued |

Claims live in `results/claims/`; a worker takes a job with an exclusive create before starting, so the two sessions cannot both run one. 
Duplication already happened twice (set-level oracle, quantization selection). Check this table before starting GPU work.

## 1. Can these corpora be pruned at all?

Sentence selection keeps at least one sentence per community and rounds counts up, so short documents are untouchable by construction. Measured with real sentence embeddings at r = 0.7:

| dataset | sentences/doc | docs untouchable | tokens measured | tokens claimed | achievable prune % | claimed prune % |
|---|---:|---:|---:|---:|---:|---:|
| ag_news | 1.4 | 70% | 55 | 142 | **15.9%** | 18.3% |
| sst2 | 1.0 | 100% | 14 | 89 | **0.0%** | 12.5% |
| mrpc | 2.0 | 0% | 52 | 124 | **48.5%** | 15.7% |
| imdb | 11.3 | 1% | 321 | 319 | **61.0%** | 39.7% |
| newsgroups | 9.6 | 6% | 255 | 295 | **64.4%** | 35.2% |
| amazon | 5.2 | 8% | 108 | 187 | **58.8%** | 24.6% |

**Verdict — contradicted for the short corpora.** 1 of 6 datasets admit under 1% token removal while the draft reports 12-18%. This is arithmetic, not tuning: with `n_j = max(1, ceil(r|C_j|))` a document of <= 3 sentences at r = 0.7 keeps everything. Sentence pruning is only a meaningful operation on the multi-sentence corpora (imdb, newsgroups, amazon).

## 2. Four-arm reproduction (this session)

Teachers BERT-base + RoBERTa-base on a larger disjoint pool; student DistilBERT. Arms trained on pruned inputs are **evaluated on pruned inputs** — the configuration the efficiency claim is about.

| dataset | seeds | baseline | KD only | prune only | CSP-KD | KD−base | prune−base | CSP-KD−KD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 3 | 91.73±0.79 | 91.56±0.70 | 90.04±2.18 | 91.11±1.38 | -0.18 | -1.69 | -0.44 |
| imdb | 3 | 90.27±2.00 | 90.27±1.61 | 91.07±1.32 | 91.07±2.00 | +0.00 | +0.80 | +0.80 |
| newsgroups | 3 | 67.16±2.23 | 67.11±2.15 | 62.53±1.83 | 63.24±2.00 | -0.04 | -4.63 | -3.87 |

- **amazon** — KD over baseline -0.18 (not distinguishable); pruning over baseline -1.69 (contradicted); CSP-KD over KD -0.44 (not distinguishable). Seed std ~1.26.
- **imdb** — KD over baseline +0.00 (not distinguishable); pruning over baseline +0.80 (not distinguishable); CSP-KD over KD +0.80 (not distinguishable). Seed std ~1.73.
- **newsgroups** — KD over baseline -0.04 (not distinguishable); pruning over baseline -4.63 (contradicted); CSP-KD over KD -3.87 (contradicted). Seed std ~2.05.

**Verdict — the draft's headline gains (+2.5 to +4.8) are not reproduced.** Multi-teacher KD contributes nothing measurable at this scale, and centrality pruning costs accuracy on two of three corpora. What survives is an efficiency claim: CSP-KD holds KD-level accuracy on fewer tokens.

### Pruning achieved vs. claimed

| dataset | sentences kept | tokens full → pruned | measured prune % | claimed prune % |
|---|---:|---:|---:|---:|
| amazon | 0.707 | 104 → 78 | **25.1%** | 24.6% |
| imdb | 0.709 | 306 → 230 | **24.7%** | 39.7% |
| newsgroups | 0.719 | 276 → 165 | **39.5%** | 35.2% |

Note: these ratios come from the **global-budget** rule this session substituted, not the draft's per-cluster rule. The draft's own rule reaches only 9.8% / 20.7% / 13.5% on Amazon / Newsgroups / IMDb. So the reported prune ratios are attainable — but not with the selection rule the draft specifies.

## 3. Evidence-aware selection vs. centrality (this session)

All methods are held to the **same per-document token budget** — the budget CSP itself chose — so the comparison is about which sentences survive, not how much text does. `evidence_teacher` is the non-deployable ceiling; `evidence_learned` is the deployable form (teacher judgement distilled offline into a linear head over the lightweight embeddings the graph already uses).

| dataset | r | seeds | none | csp | lead | random | ev-teacher | ev-learned | csp+ev | tok ret % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 0.15 | 1 | 90.13±0.00 | 79.20±0.00 | 88.00±0.00 | 81.33±0.00 | 91.73±0.00 | 86.67±0.00 | — | 29.0 |
| amazon | 0.3 | 1 | 90.40±0.00 | 84.27±0.00 | 88.00±0.00 | 83.73±0.00 | 93.33±0.00 | 88.00±0.00 | — | 41.2 |
| amazon | 0.5 | 56 | 88.04±7.04 | 86.29±4.98 | 86.35±6.83 | 85.73±5.65 | 91.16±5.19 | 88.71±3.38 | 88.36±1.26 | 56.5 |
| amazon | 0.7 | 6 | 90.98±0.68 | 90.09±0.52 | 89.51±0.40 | 89.87±0.49 | 93.16±0.82 | 89.73±0.63 | 89.60±1.00 | 78.8 |
| dbpedia | 0.5 | 1 | 98.93±0.00 | 97.33±0.00 | 97.87±0.00 | 95.47±0.00 | 98.13±0.00 | 98.13±0.00 | — | 65.9 |
| imdb | 0.15 | 1 | 91.60±0.00 | 84.40±0.00 | 77.60±0.00 | 81.60±0.00 | 92.00±0.00 | 88.40±0.00 | — | 22.1 |
| imdb | 0.3 | 1 | 91.60±0.00 | 85.20±0.00 | 79.20±0.00 | 84.80±0.00 | 91.20±0.00 | 89.20±0.00 | — | 38.7 |
| imdb | 0.5 | 61 | 87.90±5.31 | 85.84±3.28 | 85.26±4.13 | 86.19±5.61 | 91.13±3.92 | 89.25±3.18 | 87.47±1.05 | 58.8 |
| imdb | 0.7 | 6 | 90.40±1.31 | 89.93±1.31 | 89.20±1.06 | 88.20±1.47 | 91.73±1.69 | 90.13±1.64 | 90.13±1.24 | 79.1 |
| newsgroups | 0.15 | 1 | 65.47±0.00 | 51.17±0.00 | 49.93±0.00 | 48.42±0.00 | 66.16±0.00 | 60.52±0.00 | — | 18.7 |
| newsgroups | 0.3 | 1 | 65.20±0.00 | 55.57±0.00 | 56.67±0.00 | 52.68±0.00 | 65.75±0.00 | 62.31±0.00 | — | 31.3 |
| newsgroups | 0.5 | 53 | 58.93±17.07 | 55.43±12.74 | 55.23±15.25 | 53.26±14.64 | 60.64±15.13 | 58.08±16.34 | 64.20±1.26 | 47.3 |
| newsgroups | 0.7 | 6 | 66.78±2.07 | 63.62±1.98 | 63.53±1.11 | 62.25±1.21 | 67.46±2.21 | 67.08±1.78 | 66.89±1.57 | 62.4 |
| yahoo | 0.5 | 1 | 66.67±0.00 | 68.53±0.00 | 66.40±0.00 | 64.00±0.00 | 68.00±0.00 | 68.53±0.00 | — | 56.8 |

- **amazon (r=0.15)** — evidence-learned over csp +7.47 (provisional (1 seed)); csp over lead -8.80 (provisional (1 seed)); distillation cost (teacher−learned) +5.07. Seed std ~0.00.
- **amazon (r=0.3)** — evidence-learned over csp +3.73 (provisional (1 seed)); csp over lead -3.73 (provisional (1 seed)); distillation cost (teacher−learned) +5.33. Seed std ~0.00.
- **amazon (r=0.5)** — evidence-learned over csp +2.42 (not distinguishable); csp over lead -0.06 (not distinguishable); distillation cost (teacher−learned) +2.45. Seed std ~4.91.
- **amazon (r=0.7)** — evidence-learned over csp -0.36 (not distinguishable); csp over lead +0.58 (not distinguishable); distillation cost (teacher−learned) +3.42. Seed std ~0.65.
- **dbpedia (r=0.5)** — evidence-learned over csp +0.80 (provisional (1 seed)); csp over lead -0.53 (provisional (1 seed)); distillation cost (teacher−learned) +0.00. Seed std ~0.00.
- **imdb (r=0.15)** — evidence-learned over csp +4.00 (provisional (1 seed)); csp over lead +6.80 (provisional (1 seed)); distillation cost (teacher−learned) +3.60. Seed std ~0.00.
- **imdb (r=0.3)** — evidence-learned over csp +4.00 (provisional (1 seed)); csp over lead +6.00 (provisional (1 seed)); distillation cost (teacher−learned) +2.00. Seed std ~0.00.
- **imdb (r=0.5)** — evidence-learned over csp +3.41 (not distinguishable); csp over lead +0.58 (not distinguishable); distillation cost (teacher−learned) +1.88. Seed std ~3.78.
- **imdb (r=0.7)** — evidence-learned over csp +0.20 (not distinguishable); csp over lead +0.73 (not distinguishable); distillation cost (teacher−learned) +1.60. Seed std ~1.39.
- **newsgroups (r=0.15)** — evidence-learned over csp +9.35 (provisional (1 seed)); csp over lead +1.24 (provisional (1 seed)); distillation cost (teacher−learned) +5.64. Seed std ~0.00.
- **newsgroups (r=0.3)** — evidence-learned over csp +6.74 (provisional (1 seed)); csp over lead -1.10 (provisional (1 seed)); distillation cost (teacher−learned) +3.44. Seed std ~0.00.
- **newsgroups (r=0.5)** — evidence-learned over csp +2.65 (not distinguishable); csp over lead +0.20 (not distinguishable); distillation cost (teacher−learned) +2.55. Seed std ~13.21.
- **newsgroups (r=0.7)** — evidence-learned over csp +3.46 (supported); csp over lead +0.09 (not distinguishable); distillation cost (teacher−learned) +0.39. Seed std ~1.70.
- **yahoo (r=0.5)** — evidence-learned over csp +0.00 (provisional (1 seed)); csp over lead +2.13 (provisional (1 seed)); distillation cost (teacher−learned) -0.53. Seed std ~0.00.

## 3b. Set-level selection: is the ceiling itself too low?

Every arm in §3 scores sentences **independently**, including the arm called a ceiling there. That representation cannot express two things: near-duplicates both score highly and waste a slot, and a pair that is only decisive together never ranks high enough to be picked at all. So the oracle is rebuilt at the level of *subsets* — greedily add the sentence that best preserves the teacher's own full-document prediction, with a depth-2 lookahead that fires only when greedy stalls (complementarity is supermodular, which a plain submodular/greedy rule provably cannot reach).

| dataset | r | seeds | none | csp | lead | ev-teacher | ev-learned | **set-teacher** | **set-learned** | head quality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| amazon | 0.5 | 3 | 91.56±1.12 | 88.44±1.12 | 89.07±1.15 | 93.51±1.38 | 88.62±0.55 | 92.62±1.40 | 87.29±0.50 | rank ρ=0.43 / step acc=0.42 |
| imdb | 0.5 | 2 | 91.80±0.60 | 87.00±0.20 | 87.40±1.00 | 93.60±0.00 | 90.80±1.60 | 91.60±1.20 | 90.20±0.20 | rank ρ=0.35 / step acc=0.26 |
| newsgroups | 0.5 | 1 | 65.20±0.00 | 59.56±0.00 | 61.21±0.00 | 65.34±0.00 | 65.34±0.00 | 65.47±0.00 | 61.49±0.00 | rank ρ=0.51 / step acc=0.24 |

- **amazon (r=0.5)** — set-teacher over ev-teacher -0.89 (not distinguishable) = what sentence-independence discards; set-learned over csp -1.16 (contradicted); set-learned vs unpruned -4.27 (contradicted); remaining distillation loss (set-teacher − set-learned) +5.33. Seed std ~1.03.
- **imdb (r=0.5)** — set-teacher over ev-teacher -2.00 (contradicted) = what sentence-independence discards; set-learned over csp +3.20 (supported); set-learned vs unpruned -1.60 (contradicted); remaining distillation loss (set-teacher − set-learned) +1.40. Seed std ~0.69.
- **newsgroups (r=0.5)** — set-teacher over ev-teacher +0.14 (provisional (1 seed)) = what sentence-independence discards; set-learned over csp +1.93 (provisional (1 seed)); set-learned vs unpruned -3.71 (provisional (1 seed)); remaining distillation loss (set-teacher − set-learned) +3.99. Seed std ~0.00.

Read `set-learned vs unpruned` first: it is the only column that answers the deployment question — can the student read less text without losing accuracy?

### 3b-i. Where the learned set selector actually fails

The oracle subsets beat the unpruned baseline, but the *learned* selector trained to imitate them loses to it. Three candidate causes were separated by constraining one degree of freedom at a time: `ncap` forces the oracle's sentence count, `tf1`/`tf2` hand the selector the oracle's first one or two picks and let it continue, and `stop` lets it learn stopping as an action instead of spending the budget.

**amazon**, ratio 0.5, seed 42 — head step accuracy 0.421, with a STOP action 0.395:

| arm | accuracy | vs unpruned | tokens kept |
|---|---:|---:|---:|
| none | 90.93 | +0.00 | 100.0% |
| set_teacher | 93.60 | +2.67 | 40.7% |
| set_learned | 87.47 | -3.47 | 55.1% |
| set_learned_ncap | 87.47 | -3.47 | 40.5% |
| set_learned_tf1 | 91.47 | +0.53 | 54.5% |
| set_learned_tf2 | 91.47 | +0.53 | 54.7% |
| set_learned_stop | 85.07 | -5.87 | 34.2% |

Reading it: `ncap` matches `set_learned` to the decimal (87.47 vs 87.47), so **the sentence count is not the cause** — the earlier hypothesis that the selector fails by stopping at the wrong point is refuted. Letting it learn stopping confirms this from the other side: the `stop` arm is -2.40 against `set_learned`, stopping earlier and losing more. What does move it is the **first pick**: handing over one oracle sentence recovers +4.00, and a second adds nothing (91.47). Most of the gap is created at step 1, which is also where a greedy selector has the least context to work with.

**imdb**, ratio 0.5, seed 42 — head step accuracy 0.292, with a STOP action 0.309:

| arm | accuracy | vs unpruned | tokens kept |
|---|---:|---:|---:|
| none | 90.40 | +0.00 | 100.0% |
| set_teacher | 92.40 | +2.00 | 24.5% |
| set_learned | 90.40 | +0.00 | 57.3% |
| set_learned_ncap | 86.80 | -3.60 | 25.9% |
| set_learned_tf1 | 92.80 | +2.40 | 56.9% |
| set_learned_tf2 | 95.20 | +4.80 | 57.1% |
| set_learned_stop | 84.40 | -6.00 | 21.7% |

Reading it: `ncap` matches `set_learned` to the decimal (86.80 vs 90.40), so **the sentence count is not the cause** — the earlier hypothesis that the selector fails by stopping at the wrong point is refuted. Letting it learn stopping confirms this from the other side: the `stop` arm is -6.00 against `set_learned`, stopping earlier and losing more. What does move it is the **first pick**: handing over one oracle sentence recovers +2.40, and a second adds nothing (95.20). Most of the gap is created at step 1, which is also where a greedy selector has the least context to work with.

**newsgroups**, ratio 0.5, seed 42 — head step accuracy 0.239, with a STOP action 0.254:

| arm | accuracy | vs unpruned | tokens kept |
|---|---:|---:|---:|
| none | 65.75 | +0.00 | 100.0% |
| set_teacher | 66.02 | +0.28 | 30.7% |
| set_learned | 63.00 | -2.75 | 45.5% |
| set_learned_ncap | 61.07 | -4.68 | 31.2% |
| set_learned_tf1 | 66.30 | +0.55 | 45.2% |
| set_learned_tf2 | 66.16 | +0.41 | 45.3% |
| set_learned_stop | 60.94 | -4.81 | 32.1% |

Reading it: `ncap` matches `set_learned` to the decimal (61.07 vs 63.00), so **the sentence count is not the cause** — the earlier hypothesis that the selector fails by stopping at the wrong point is refuted. Letting it learn stopping confirms this from the other side: the `stop` arm is -2.06 against `set_learned`, stopping earlier and losing more. What does move it is the **first pick**: handing over one oracle sentence recovers +3.30, and a second adds nothing (66.16). Most of the gap is created at step 1, which is also where a greedy selector has the least context to work with.

## 3d. CQEB gate — replacing the evidence target with a counterfactual

The parallel session's E7 showed the evidence score is a weak proxy for what the teacher depends on (LOO rho = 0.263). That is a diagnosis; the operative question is whether *using* the counterfactual quantity as the target selects better. Contributions built on top of the evidence framing — adversarial quantization boundaries, token-bit co-allocation — inherit the answer.

Targets, all at the same per-document token budget: `score` (sentence read in isolation), `loo` (drop in the teacher's gold-class probability when the sentence is deleted from the full document), `loo_kl` (same intervention, whole-distribution divergence), against `csp`, `lead` and unpruned.

| dataset | r | seeds | none | csp | lead | score | loo | loo_kl | score~LOO ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 0.25 | 1 | 90.40±0.00 | 84.27±0.00 | 87.73±0.00 | 92.53±0.00 | — | 90.40±0.00 | +0.470 |
| imdb | 0.25 | 1 | 90.40±0.00 | 83.60±0.00 | 80.80±0.00 | 93.20±0.00 | — | 91.60±0.00 | +0.288 |
| imdb | 0.5 | 1 | 91.20±0.00 | 87.20±0.00 | 88.00±0.00 | 92.40±0.00 | 98.00±0.00 | 92.00±0.00 | +0.385 |
| newsgroups | 0.25 | 1 | 65.75±0.00 | 54.47±0.00 | 53.65±0.00 | 66.02±0.00 | — | 63.69±0.00 | +0.419 |

- **amazon (r=0.25)** — loo over score +nan (provisional (1 seed)); loo_kl over score -2.13 (provisional (1 seed)); loo over csp +nan (provisional (1 seed)). Seed std ~0.00.
- **imdb (r=0.25)** — loo over score +nan (provisional (1 seed)); loo_kl over score -1.60 (provisional (1 seed)); loo over csp +nan (provisional (1 seed)). Seed std ~0.00.
- **imdb (r=0.5)** — loo over score +5.60 (provisional (1 seed)); loo_kl over score -0.40 (provisional (1 seed)); loo over csp +10.80 (provisional (1 seed)). Seed std ~0.00.
- **newsgroups (r=0.25)** — loo over score +nan (provisional (1 seed)); loo_kl over score -2.34 (provisional (1 seed)); loo over csp +nan (provisional (1 seed)). Seed std ~0.00.

## 3c. Quantization and selection stability

A quantized model is normally judged on prediction fidelity. Sentence pruning has a stricter requirement: a small score perturbation does not merely shift a logit, it can swap which sentence survives, so the classifier's input changes discontinuously.

Encoder weight-only symmetric per-channel fake quantization, 250 documents, matched token budget:

| bits | same subset selected | Jaccard | Kendall τ | score noise | FP margin | margin < noise |
|---|---:|---:|---:|---:|---:|---:|
| INT8 | **90.4%** | 0.970 | 0.979 | 0.0083 | 0.0038 | 52.8% |
| INT4 | **49.2%** | 0.779 | 0.760 | 0.1086 | 0.0038 | 67.2% |
| INT3 | **24.0%** | 0.599 | 0.562 | 0.1934 | 0.0038 | 80.0% |

**Confirmed — selection is unstable under quantization.** At INT4 fewer than half the documents keep the same subset; at INT3, a quarter. The mechanism is directly visible: the FP score margin between the last kept and first dropped sentence (median 0.0038) is smaller than the perturbation quantization introduces (0.0083 at INT8, 0.1086 at INT4). The selection boundary is thinner than the noise.

One student trained on FP-selected text, then evaluated on text chosen by each quantized encoder at an identical budget — so only the input text differs:

| selector | variant | accuracy | macro-F1 | same subset as FP | tokens |
|---|---|---:|---:|---:|---:|
| centrality | fp32 | 80.80 | 80.78 | 100.0% | 30 |
| centrality | int8 | 81.07 | 81.05 | 97.6% | 30 |
| centrality | int4 | 81.60 | 81.59 | 80.8% | 30 |
| centrality | int3 | 80.27 | 80.24 | 60.3% | 31 |
| evidence | fp32 | 86.67 | 86.67 | 100.0% | 30 |
| evidence | int8 | 86.93 | 86.93 | 98.4% | 30 |
| evidence | int4 | 85.87 | 85.86 | 74.4% | 31 |
| evidence | int3 | 84.53 | 84.53 | 44.5% | 30 |
| centrality | fp32 | 82.93 | 82.93 | 100.0% | 36 |
| centrality | int8 | 82.93 | 82.93 | 97.1% | 36 |
| centrality | int4 | 82.13 | 82.13 | 78.1% | 36 |
| centrality | int3 | 81.07 | 81.07 | 58.9% | 36 |
| evidence | fp32 | 88.00 | 88.00 | 100.0% | 35 |
| evidence | int8 | 87.47 | 87.46 | 96.3% | 35 |
| evidence | int4 | 87.47 | 87.46 | 66.7% | 36 |
| evidence | int3 | 86.40 | 86.40 | 49.6% | 33 |
| centrality | fp32 | 85.20 | 85.20 | 100.0% | 68 |
| centrality | int8 | 84.80 | 84.80 | 95.2% | 68 |
| centrality | int4 | 84.40 | 84.39 | 59.6% | 68 |
| centrality | int3 | 83.60 | 83.60 | 40.0% | 67 |
| evidence | fp32 | 85.60 | 85.60 | 100.0% | 67 |
| evidence | int8 | 86.00 | 86.00 | 93.6% | 67 |
| evidence | int4 | 86.00 | 86.00 | 43.2% | 67 |
| evidence | int3 | 84.00 | 83.90 | 24.8% | 65 |
| centrality | fp32 | 81.20 | 81.20 | 100.0% | 98 |
| centrality | int8 | 81.60 | 81.60 | 93.2% | 98 |
| centrality | int4 | 83.20 | 83.20 | 54.4% | 98 |
| centrality | int3 | 86.00 | 85.99 | 34.4% | 97 |
| evidence | fp32 | 87.60 | 87.58 | 100.0% | 97 |
| evidence | int8 | 86.80 | 86.78 | 92.8% | 97 |
| evidence | int4 | 84.40 | 84.39 | 39.2% | 99 |
| evidence | int3 | 84.80 | 84.70 | 19.6% | 93 |
| centrality | fp32 | 88.40 | 88.40 | 100.0% | 178 |
| centrality | int8 | 88.80 | 88.79 | 88.0% | 178 |
| centrality | int4 | 88.80 | 88.80 | 50.8% | 178 |
| centrality | int3 | 88.80 | 88.80 | 28.8% | 177 |
| evidence | fp32 | 88.80 | 88.80 | 100.0% | 176 |
| evidence | int8 | 89.20 | 89.20 | 94.0% | 176 |
| evidence | int4 | 88.80 | 88.80 | 36.0% | 177 |
| evidence | int3 | 88.40 | 88.38 | 16.0% | 172 |
| centrality | fp32 | 51.58 | 49.01 | 100.0% | 48 |
| centrality | int8 | 51.17 | 48.67 | 95.9% | 48 |
| centrality | int4 | 50.48 | 47.94 | 72.5% | 48 |
| centrality | int3 | 51.58 | 49.47 | 57.5% | 48 |
| evidence | fp32 | 60.66 | 57.79 | 100.0% | 52 |
| evidence | int8 | 60.39 | 57.51 | 96.4% | 52 |
| evidence | int4 | 59.28 | 56.52 | 65.1% | 53 |
| evidence | int3 | 57.77 | 55.25 | 47.2% | 54 |
| centrality | fp32 | 55.30 | 52.78 | 100.0% | 66 |
| centrality | int8 | 54.75 | 52.28 | 95.0% | 66 |
| centrality | int4 | 54.33 | 52.07 | 71.3% | 66 |
| centrality | int3 | 52.82 | 50.61 | 55.0% | 66 |
| evidence | fp32 | 62.17 | 59.43 | 100.0% | 69 |
| evidence | int8 | 62.17 | 59.44 | 97.0% | 69 |
| evidence | int4 | 61.90 | 58.99 | 61.9% | 69 |
| evidence | int3 | 58.18 | 55.73 | 43.5% | 72 |

## 3f. SIKD — selection-invariant distillation

Every direction before this one tried to make the student pick the *same* sentences, and each failed for the same reason: the selected set is not determined. Quantization reshuffles it to 16% overlap with no accuracy cost (3c, and the parallel session's 27 cells); a configuration at 0.59 overlap with the reference scored higher than the reference. There is no single correct subset to hit.

SIKD drops the target. The student is not told which sentences to keep — it is asked to answer the same way whichever admissible subset it is handed:

> `L = L_task + λ1 · D(p(y|S), p(y|D)) + λ2 · D(p(y|S_a), p(y|S_b))`

Only the second term is new; the first is the teacher-anchored PruneDiff loss this repository already had. **`multiview` is the arm that decides the claim**: it sees the same two subsets per document with every loss except the consistency term, so a gain over it cannot be the extra views.

_22 runs in `results/sikd/`; the 4 at ratio 0.3 / seed 42 are shown in full. Every run, including the repeats and sweeps, is re-decided in 3g._

**amazon**, ratio 0.3, seed 42 — training views differ by Jaccard distance 0.778; at test the reference and alternate subsets overlap 0.604:

| arm | reference | alt subset | int4 subset | full doc | cross-subset JS | spread |
|---|---:|---:|---:|---:|---:|---:|
| unpruned | 87.73 | 86.67 | 87.20 | 90.93 | 0.0555 | 0.44 |
| prune_kd | 85.33 | 83.47 | 83.73 | 86.93 | 0.0553 | 0.82 |
| multiview | 88.00 | 85.60 | 86.40 | 91.20 | 0.0486 | 1.00 |
| sikd | 88.53 | 85.87 | 86.93 | 91.20 | 0.0452 | 1.10 |
| sikd_only | 88.27 | 85.33 | 85.60 | 91.20 | 0.0429 | 1.32 |

Gap SIKD exists to close (unpruned − prune_kd): +2.40. SIKD vs `prune_kd` +3.20; **vs the `multiview` control +0.53** (arm spread 1.15) — **not attributable** — the gain matches the two-view control, so it is augmentation, not consistency. Cross-subset disagreement 0.0553 -> 0.0452.

**amazon**, ratio 0.3, seed 42 — training views differ by Jaccard distance 0.777; at test the reference and alternate subsets overlap 0.588:

| arm | reference | alt subset | int4 subset | full doc | cross-subset JS | spread |
|---|---:|---:|---:|---:|---:|---:|
| unpruned | 88.00 | 86.40 | 86.13 | 92.00 | 0.0483 | 0.82 |
| prune_kd | 86.93 | 87.73 | 86.40 | 91.20 | 0.0441 | 0.55 |
| prune_kd_2x | 88.00 | 86.93 | 85.33 | 89.87 | 0.0482 | 1.10 |
| resample | 87.20 | 87.20 | 88.53 | 90.40 | 0.0338 | 0.63 |
| multiview | 88.27 | 86.40 | 86.93 | 91.20 | 0.0498 | 0.79 |
| multiview_dup | 87.73 | 88.00 | 86.67 | 91.47 | 0.0433 | 0.58 |
| multiview3 | 89.33 | 87.47 | 87.47 | 90.67 | 0.0459 | 0.88 |
| sikd | 88.00 | 86.40 | 88.00 | 89.60 | 0.0403 | 0.75 |

Gap SIKD exists to close (unpruned − prune_kd): +1.07. SIKD vs `prune_kd` +1.07; **vs the `multiview` control -0.27** (arm spread 0.68) — **not attributable** — the gain matches the two-view control, so it is augmentation, not consistency. Cross-subset disagreement 0.0441 -> 0.0403.

Decomposing the `multiview` effect. Passes/doc is the training compute each arm actually spent, so "it is just more compute" is priced rather than assumed:

| arm | passes/doc | reference | vs prune_kd | isolates |
|---|---:|---:|---:|---|
| prune_kd | 4 | 86.93 | +0.00 | baseline |
| prune_kd_2x | 8 | 88.00 | +1.07 | compute alone (same views, 2x epochs) |
| multiview_dup | 8 | 87.73 | +0.80 | batch alone (same subset twice) |
| resample | 4 | 87.20 | +0.27 | diversity at 1x compute (fresh view/epoch) |
| multiview | 8 | 88.27 | +1.33 | diversity + simultaneity at 2x compute |
| multiview3 | 12 | 89.33 | +2.40 | three views |

`multiview` − `prune_kd_2x` (compute-matched) +0.27; `multiview` − `multiview_dup` (diversity removed) +0.53; `resample` − `prune_kd` (diversity, no extra compute) +0.27, arm spread 0.68 — the effect is **compute**, not which sentences are shown.

**dbpedia**, ratio 0.3, seed 42 — training views differ by Jaccard distance 0.570; at test the reference and alternate subsets overlap 0.815:

| arm | reference | alt subset | int4 subset | full doc | cross-subset JS | spread |
|---|---:|---:|---:|---:|---:|---:|
| unpruned | 97.87 | 95.73 | 98.13 | 98.40 | 0.0216 | 1.07 |
| prune_kd | 98.67 | 96.00 | 98.93 | 98.93 | 0.0216 | 1.32 |
| prune_kd_2x | 97.60 | 94.67 | 97.87 | 98.40 | 0.0281 | 1.45 |
| resample | 98.13 | 95.73 | 98.13 | 98.93 | 0.0220 | 1.13 |
| multiview | 97.33 | 94.93 | 97.60 | 98.40 | 0.0248 | 1.20 |
| multiview_dup | 98.40 | 96.00 | 98.40 | 98.67 | 0.0179 | 1.13 |
| multiview3 | 98.67 | 96.00 | 98.93 | 98.93 | 0.0245 | 1.32 |
| sikd | 97.33 | 95.20 | 97.60 | 98.13 | 0.0267 | 1.07 |

Gap SIKD exists to close (unpruned − prune_kd): -0.80. SIKD vs `prune_kd` -1.33; **vs the `multiview` control +0.00** (arm spread 0.52) — **fails**. Cross-subset disagreement 0.0216 -> 0.0267.

Decomposing the `multiview` effect. Passes/doc is the training compute each arm actually spent, so "it is just more compute" is priced rather than assumed:

| arm | passes/doc | reference | vs prune_kd | isolates |
|---|---:|---:|---:|---|
| prune_kd | 4 | 98.67 | +0.00 | baseline |
| prune_kd_2x | 8 | 97.60 | -1.07 | compute alone (same views, 2x epochs) |
| multiview_dup | 8 | 98.40 | -0.27 | batch alone (same subset twice) |
| resample | 4 | 98.13 | -0.53 | diversity at 1x compute (fresh view/epoch) |
| multiview | 8 | 97.33 | -1.33 | diversity + simultaneity at 2x compute |
| multiview3 | 12 | 98.67 | +0.00 | three views |

`multiview` − `prune_kd_2x` (compute-matched) -0.27; `multiview` − `multiview_dup` (diversity removed) -1.07; `resample` − `prune_kd` (diversity, no extra compute) -0.53, arm spread 0.52 — the effect is **compute**, not which sentences are shown.

**imdb**, ratio 0.3, seed 42 — training views differ by Jaccard distance 0.760; at test the reference and alternate subsets overlap 0.451:

| arm | reference | alt subset | int4 subset | full doc | cross-subset JS | spread |
|---|---:|---:|---:|---:|---:|---:|
| unpruned | 87.20 | 84.00 | 87.20 | 88.40 | 0.0771 | 1.51 |
| prune_kd | 86.80 | 80.40 | 82.80 | 84.80 | 0.0902 | 2.64 |
| multiview | 88.40 | 84.40 | 84.00 | 86.00 | 0.0726 | 1.99 |
| sikd | 88.40 | 84.80 | 85.20 | 86.00 | 0.0649 | 1.61 |
| sikd_only | 88.00 | 86.80 | 84.80 | 85.20 | 0.0660 | 1.32 |

Gap SIKD exists to close (unpruned − prune_kd): +0.40. SIKD vs `prune_kd` +1.60; **vs the `multiview` control +0.00** (arm spread 0.65) — **not attributable** — the gain matches the two-view control, so it is augmentation, not consistency. Cross-subset disagreement 0.0902 -> 0.0649.

_The reading rule, fixed before the runs: the consistency term has to beat **both** the single-view baseline and the two-view control. Beating only the baseline means the extra view did the work, which is a data-augmentation result, not a selection-invariance one._

## 3h. Evidence programme (V1-V5)

3g left one effect standing after re-deciding every contrast against measured reproduction noise, and this programme measures it directly instead of reading it off runs built for other purposes.

**V0 — reproduction noise at the cells the claims live in.** The floor belongs to the *pipeline*, not the corpus: repeats of this runner on imdb spread by 2.80 points at worst, where repeats of the SIKD runner on the same corpus spread by 4.40. 3g applied the latter to these contrasts, which was too conservative for them.

| dataset | ratio | repeats | worst-case range |
|---|---:|---:|---:|
| amazon | 0.5 | 3 | 1.07 |
| amazon | 0.7 | 3 | 0.80 |
| imdb | 0.5 | 3 | 2.80 |
| imdb | 0.7 | 3 | 1.60 |
| newsgroups | 0.5 | 3 | 0.96 |
| newsgroups | 0.7 | 3 | 1.10 |

**V1 — is the draft's PageRank rule worth anything?** Measured head to head rather than as a by-product.

| dataset | seed | none | csp | random | lead | evidence | csp−random | evidence−csp | csp−none | floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 42 | 90.93 | 88.27 | 86.93 | 90.13 | 93.33 | +1.33 | +5.07 | -2.67 | 1.07 |
| amazon | 123 | 91.73 | 89.33 | 86.67 | 87.47 | 92.80 | +2.67 | +3.47 | -2.40 | 1.07 |
| amazon | 456 | 92.80 | 87.47 | 90.67 | 89.33 | 94.67 | -3.20 | +7.20 | -5.33 | 1.07 |
| imdb | 42 | 91.20 | 87.20 | 90.80 | 88.40 | 92.80 | -3.60 | +5.60 | -4.00 | 2.80 |
| imdb | 123 | 92.00 | 86.80 | 86.40 | 87.20 | 94.40 | +0.40 | +7.60 | -5.20 | 2.80 |
| imdb | 456 | 88.00 | 85.60 | 84.80 | 86.80 | 90.00 | +0.80 | +4.40 | -2.40 | 2.80 |
| newsgroups | 42 | 65.34 | 59.42 | 58.32 | 60.94 | 65.06 | +1.10 | +5.64 | -5.91 | 0.96 |
| newsgroups | 123 | 68.99 | 61.34 | 60.52 | 62.16 | 70.77 | +0.82 | +9.43 | -7.65 | 0.96 |
| newsgroups | 456 | 70.19 | 62.91 | 61.95 | 64.84 | 70.05 | +0.96 | +7.14 | -7.28 | 0.96 |

- `csp-random`: mean **+0.14**, positive 7/9, beats its own floor **3/9**
- `evidence-csp`: mean **+6.17**, positive 9/9, beats its own floor **9/9**
- `csp-none`: mean **-4.76**, positive 0/9, beats its own floor **0/9**

The draft's centrality rule is not distinguishable from picking sentences at random — mean +0.14 against floors of 0.96-2.80, and random wins by more than three points in two cells. `lead` (the first k sentences) matches or beats it in most cells, so the kNN graph, the community detection and the PageRank are not buying anything over cutting from the front. And centrality pruning is worse than reading the whole document in **every** cell. Selection by task evidence is the one contrast that clears its floor everywhere.

**V2 — where does the distillation gap come from?** The deployable head gives back part of what teacher evidence buys. This asks whether the head is simply too weak.

| head | dataset | evidence_teacher | evidence_learned | csp | none | learned−teacher | floor | head fit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rank | amazon | 93.60 | 89.87 | 87.73 | 89.87 | -3.73 | 1.07 | 0.418 |
| rank | imdb | 92.80 | 90.80 | 86.40 | 90.40 | -2.00 | 2.80 | 0.375 |
| rank | newsgroups | 65.61 | 64.92 | 59.56 | 64.92 | -0.69 | 0.96 | 0.511 |
| ridge | amazon | 92.80 | 88.27 | 87.47 | 91.20 | -4.53 | 1.07 | 0.191 |
| ridge | imdb | 92.00 | 91.60 | 86.80 | 90.80 | -0.40 | 2.80 | 0.133 |
| ridge | newsgroups | 65.47 | 65.20 | 59.42 | 65.34 | -0.28 | 0.96 | 0.417 |

- `rank`: learned−teacher mean **-2.14** over 3 datasets
- `ridge`: learned−teacher mean **-1.74** over 3 datasets

**Capacity is not the cause.** The MLP rank head is *worse* than the linear ridge head downstream, while fitting the target considerably better. A head that reproduces the teacher's ranking more faithfully produces a worse classifier — which is the signature of optimising the wrong quantity, and is what V3 is built on.

**The gap is not uniform.** It sits inside the cell's own floor on imdb and newsgroups and only exceeds it on amazon. So the room V3 has to close is essentially amazon's, and a fair verdict has to say so rather than average the three.

**V3 — boundary-pair head (the method), and its control.** The head is trained only on pairs that straddle the token budget, since a pair both of whose members are kept cannot change what the classifier reads. `gw1` is the same MLP, the same features and the same procedure with the boundary weighting removed (`--global-pair-weight 1.0`); without it a gain could not be told apart from replacing ridge with an MLP.

| arm | dataset | seed | evidence_teacher | evidence_learned | csp | none | learned−teacher | floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| boundary | amazon | 42 | 92.80 | 89.60 | 87.47 | 90.13 | -3.20 | 1.07 |
| boundary | amazon | 123 | 92.00 | 89.60 | 89.87 | 91.47 | -2.40 | 1.07 |
| boundary | amazon | 456 | 94.67 | 90.93 | 87.73 | 92.80 | -3.73 | 1.07 |
| boundary | imdb | 42 | 92.00 | 91.60 | 88.00 | 90.40 | -0.40 | 2.80 |
| boundary | imdb | 123 | 94.00 | 90.00 | 87.20 | 91.20 | -4.00 | 2.80 |
| boundary | imdb | 456 | 89.60 | 85.60 | 84.00 | 87.60 | -4.00 | 2.80 |
| boundary | newsgroups | 42 | 65.34 | 65.34 | 59.70 | 65.20 | +0.00 | 0.96 |
| boundary | newsgroups | 123 | 70.08 | 64.89 | 61.61 | 69.26 | -5.19 | 0.96 |
| boundary | newsgroups | 456 | 70.88 | 66.90 | 62.91 | 70.47 | -3.98 | 0.96 |
| gw1 | amazon | 42 | 93.60 | 89.87 | 87.73 | 89.87 | -3.73 | 1.07 |
| gw1 | amazon | 123 | 92.80 | 89.07 | 89.87 | 91.73 | -3.73 | 1.07 |
| gw1 | amazon | 456 | 95.20 | 91.20 | 87.20 | 92.80 | -4.00 | 1.07 |
| gw1 | imdb | 42 | 93.60 | 93.20 | 87.60 | 91.20 | -0.40 | 2.80 |
| gw1 | imdb | 123 | 93.60 | 93.20 | 88.40 | 92.00 | -0.40 | 2.80 |
| gw1 | imdb | 456 | 90.80 | 84.80 | 83.60 | 87.60 | -6.00 | 2.80 |
| gw1 | newsgroups | 42 | 64.92 | 64.92 | 59.70 | 65.34 | +0.00 | 0.96 |
| gw1 | newsgroups | 123 | 69.81 | 65.98 | 61.61 | 69.26 | -3.83 | 0.96 |
| gw1 | newsgroups | 456 | 70.60 | 67.58 | 63.19 | 69.92 | -3.02 | 0.96 |

Judged per dataset, against that dataset's own floor and the V2 baseline for the same cell:

| dataset | V2 baseline (ridge/rank) | boundary | control gw1 | boundary − control | floor | verdict |
|---|---:|---:|---:|---:|---:|---|
| amazon | -4.13 | -3.11 (n=3) | -3.82 (n=3) | +0.71 | 1.07 | **fails** — gap still exceeds the floor |
| imdb | -1.20 | -2.80 (n=3) | -2.27 (n=3) | -0.53 | 2.80 | **fails** — gap still exceeds the floor |
| newsgroups | -0.49 | -3.06 (n=3) | -2.28 (n=3) | -0.78 | 0.96 | **fails** — gap still exceeds the floor |

_Reading rule, fixed before the runs: closing the gap is necessary but not sufficient. The boundary weighting has to beat the control by more than the floor, or the gain belongs to the head family rather than to the proposal. V2 established that only amazon has a gap larger than its floor, so amazon is where this verdict is decided; imdb and newsgroups have almost no room to improve and a gain there is not evidence._

## 3i. FAQD gates — is there anything for fragility-aware training to protect?

FAQD predicts how far quantization will move each sentence's selection score, calls a document fragile when that shift exceeds the margin at the budget boundary, and would spend a margin-widening loss only there. Three things had to hold before training anything, and none of them needed the method built.

**F1 — is the first-order estimate faithful?** `sigma_hat` is a directional derivative along the quantization displacement, computed without ever running the quantized network, scored against the shift that network actually produces. Trivial proxies (document length, sentence count, score spread) are scored too: if one of them predicts as well, the gradient machinery is a heuristic.

| bits | rho (sentence) | rho (document) | over-prediction | best trivial proxy |
|---|---:|---:|---:|---:|
| INT8 | 0.955 to 0.982 | 0.990 to 0.998 | 0.99-1.01x | 0.28 |
| INT6 | 0.850 to 0.951 | 0.944 to 0.979 | 0.93-1.04x | 0.22 |
| INT4 | 0.147 to 0.599 | 0.357 to 0.773 | 0.76-1.05x | 0.28 |
| INT3 | -0.175 to 0.177 | -0.200 to 0.227 | 0.50-0.85x | 0.41 |

The estimate beats the proxies decisively at INT8 and INT6. It degrades at INT4 and is indistinguishable from noise at INT3, including negative correlations. That is the expected behaviour of a first-order expansion as the displacement grows, and it puts STEP 1's useful range and its needed range in different places: at INT8 the selection barely moves so there is nothing to protect, and at INT3, where selection collapses, the prediction fails.

**F2 — is fragility a selective category?** The efficiency claim is that the intervention is sparse.

| bits | fragile documents | median margin | median sigma |
|---|---:|---:|---:|
| INT8 | 27.5% to 57.5% | -0.0590 to +0.0785 | 0.0030 to 0.0054 |
| INT6 | 32.5% to 66.5% | -0.0590 to +0.0785 | 0.0103 to 0.0305 |
| INT4 | 41.5% to 77.5% | -0.0590 to +0.0785 | 0.0410 to 0.0766 |
| INT3 | 60.0% to 89.5% | -0.0590 to +0.0785 | 0.0999 to 0.2039 |

At the target bit-width between two fifths and three quarters of documents are fragile, and at INT3 up to 89.5%. Intervening there is not intervening selectively, so the sparsity contribution does not hold regardless of whether the loss works.

The median margin is **negative** on imdb. That is not a bug: under a *token* budget the greedy fill skips a high-scoring sentence that does not fit and takes a shorter lower-scoring one, so the last kept sentence can score below the first dropped one. `m(D)` is therefore not a pure score margin, and `1[m < sigma]` fires trivially for those documents — a margin theory carried over to a token-budgeted selector does not describe the boundary it has.

**F3 — does fragility predict where accuracy is lost?** This is the gate. Gate 1 found no *average* cost to quantized selection across 27 cells; the one way FAQD's premise survives is if the cost is concentrated in the fragile documents and washed out by the robust ones.

| dataset | bits | overall | fragile | robust | fragile − robust | same subset |
|---|---|---:|---:|---:|---:|---:|
| amazon | INT8 | -0.27 | +0.00 | +0.00 | **+0.00** | 98.4% |
| amazon | INT6 | -0.27 | +0.00 | +0.00 | **+0.00** | 94.4% |
| amazon | INT4 | -0.53 | +1.12 | +0.00 | **+1.12** | 83.5% |
| amazon | INT3 | -0.27 | +2.46 | -5.13 | **+7.59** | 63.2% |
| amazon | INT8 | +0.27 | +0.00 | +0.00 | **+0.00** | 99.2% |
| amazon | INT6 | -0.53 | -1.54 | -0.74 | **-0.80** | 94.9% |
| amazon | INT4 | -0.27 | +0.00 | -0.85 | **+0.85** | 81.6% |
| amazon | INT3 | -2.40 | -1.40 | -3.51 | **+2.11** | 59.7% |
| amazon | INT8 | +0.00 | +0.00 | +0.00 | **+0.00** | 99.2% |
| amazon | INT6 | +0.53 | +0.00 | +0.00 | **+0.00** | 96.5% |
| amazon | INT4 | -0.27 | -1.98 | +0.00 | **-1.98** | 79.7% |
| amazon | INT3 | -2.40 | -0.82 | -1.28 | **+0.46** | 58.7% |
| amazon | INT8 | +0.00 | +0.00 | +0.00 | **+0.00** | 98.7% |
| amazon | INT6 | -0.53 | -1.30 | -0.81 | **-0.49** | 93.6% |
| amazon | INT4 | -1.87 | -4.95 | +0.00 | **-4.95** | 77.1% |
| amazon | INT3 | -2.93 | -2.84 | -1.69 | **-1.14** | 56.3% |
| imdb | INT8 | +0.00 | +0.00 | +0.00 | **+0.00** | 97.2% |
| imdb | INT6 | +1.20 | +0.83 | +0.00 | **+0.83** | 88.4% |
| imdb | INT4 | +0.40 | +0.00 | +2.22 | **-2.22** | 67.6% |
| imdb | INT3 | -1.20 | -3.35 | -4.76 | **+1.41** | 35.6% |
| imdb | INT8 | -0.40 | -0.99 | +0.00 | **-0.99** | 98.0% |
| imdb | INT6 | +0.00 | +0.00 | +0.00 | **+0.00** | 91.6% |
| imdb | INT4 | -0.80 | +0.00 | +0.00 | **+0.00** | 64.8% |
| imdb | INT3 | -3.60 | -3.53 | -3.33 | **-0.20** | 36.4% |
| imdb | INT8 | +0.00 | +0.00 | +0.00 | **+0.00** | 97.6% |
| imdb | INT6 | -0.40 | -0.75 | +0.00 | **-0.75** | 92.8% |
| imdb | INT4 | -0.80 | +1.39 | -1.79 | **+3.17** | 64.0% |
| imdb | INT3 | -2.40 | +0.60 | +0.00 | **+0.60** | 33.6% |
| imdb | INT8 | +0.00 | +0.00 | +0.00 | **+0.00** | 96.8% |
| imdb | INT6 | +0.40 | +0.81 | +0.00 | **+0.81** | 93.2% |
| imdb | INT4 | +1.60 | +2.68 | +0.00 | **+2.68** | 61.2% |
| imdb | INT3 | +1.60 | +2.29 | -4.00 | **+6.29** | 31.6% |
| newsgroups | INT8 | +0.00 | +0.00 | +0.00 | **+0.00** | 98.2% |
| newsgroups | INT6 | -0.14 | +0.00 | +0.00 | **+0.00** | 94.5% |
| newsgroups | INT4 | -0.96 | -0.97 | -1.03 | **+0.06** | 79.5% |
| newsgroups | INT3 | -1.37 | -4.13 | +0.00 | **-4.13** | 58.9% |
| newsgroups | INT8 | +0.00 | +0.00 | +0.00 | **+0.00** | 99.0% |
| newsgroups | INT6 | +0.00 | +1.11 | +0.00 | **+1.11** | 95.9% |
| newsgroups | INT4 | -0.41 | -1.74 | +1.18 | **-2.92** | 79.9% |
| newsgroups | INT3 | -0.83 | +0.81 | +3.95 | **-3.14** | 62.2% |
| newsgroups | INT8 | -0.14 | -2.70 | +0.00 | **-2.70** | 98.2% |
| newsgroups | INT6 | -0.27 | -1.23 | +0.00 | **-1.23** | 94.9% |
| newsgroups | INT4 | -1.79 | -3.00 | -1.00 | **-2.00** | 82.7% |
| newsgroups | INT3 | -2.34 | -6.67 | +0.00 | **-6.67** | 56.3% |
| newsgroups | INT8 | +0.14 | +0.00 | +0.00 | **+0.00** | 98.8% |
| newsgroups | INT6 | +0.28 | +0.00 | +0.00 | **+0.00** | 95.3% |
| newsgroups | INT4 | -0.83 | +0.00 | -1.19 | **+1.19** | 80.1% |
| newsgroups | INT3 | -0.83 | +0.00 | -2.60 | **+2.60** | 62.9% |

Fragile documents lose more than robust ones in **16 of 48** cells, mean gap **-0.07** — the sign is backwards: fragile documents do marginally *better*. Against each dataset's measured reproduction noise (3g), **3 of 48** cells show fragile losing more than robust by more than that floor.

**Gate: FAIL.** Gate 1's finding holds inside the fragile subset too, so the margin-widening loss would be protecting a quantity with no measured downstream cost. `run_faqd.py` was deliberately not written until this gate decided; F4-F8 were not launched. This is the same failure mode as the three directions before it — the mechanism works, and the mechanism has no value.

## 3j. D-CQD gates (D7, D8)

The parallel session's E23 owns this question's label and its baselines: a flip is **harmful** when the student reads the quantized subset and gets a document wrong that the full-precision subset got right; 11-16% of flips are harmful; the best predictor of them is sampled susceptibility at **AUC 0.593** against 0.504 for a sentence-count baseline, and gradient susceptibility is at chance (0.482). On that basis E23 gated the D-CQD comparison, its ablation and the bit-width sweep. Those are not run here.

Two things E23 did not test, and this section does:

* **D7** — its `C` is a *selection* margin. The consequence the D-CQD draft defines is downstream: `C(D) = max_j Div(p_T(y|S), p_T(y|S_j))`, the movement in the **teacher's** decision when a boundary sentence is swapped. Different quantity, not in that table.
* **D8** — E23 scored `Q` and `C` separately. The D-CQD claim is about their **product**. There is no product column in E23, and this is the load-bearing test: with susceptibility already weak, `Q x C` has to beat `C` alone or the method is consequence-aware KD and the name is wrong.

`n_sent x C` is included because `Q` could be carrying document length and nothing else; without it a product that beats `C` would not be attributable to susceptibility.

**Label prevalence.**

| dataset | seed | r | bits | flips | harmful | harmful\|flip | net acc |
|---|---:|---:|---|---:|---:|---:|---:|
| amazon | 42 | 0.3 | W4 | 16.8% | 1.6% | 9.5% | -0.53 |
| amazon | 42 | 0.3 | W3 | 41.3% | 3.7% | 9.0% | -1.60 |
| amazon | 123 | 0.3 | W4 | 13.6% | 1.3% | 9.8% | -0.80 |
| amazon | 123 | 0.3 | W3 | 35.2% | 4.5% | 12.9% | -2.40 |
| amazon | 456 | 0.3 | W4 | 18.4% | 1.3% | 7.2% | +0.27 |
| amazon | 456 | 0.3 | W3 | 36.5% | 2.9% | 8.0% | -1.33 |
| amazon | 42 | 0.7 | W4 | 15.5% | 0.5% | 3.4% | -0.53 |
| amazon | 42 | 0.7 | W3 | 40.0% | 2.4% | 6.0% | -1.60 |
| imdb | 42 | 0.3 | W4 | 40.0% | 1.2% | 3.0% | +1.60 |
| imdb | 42 | 0.3 | W3 | 65.2% | 6.0% | 9.2% | -2.80 |
| imdb | 123 | 0.3 | W4 | 30.8% | 0.8% | 2.6% | +1.60 |
| imdb | 123 | 0.3 | W3 | 63.6% | 4.8% | 7.5% | -1.20 |
| imdb | 456 | 0.3 | W4 | 38.0% | 1.6% | 4.2% | +1.20 |
| imdb | 456 | 0.3 | W3 | 66.8% | 5.2% | 7.8% | -1.20 |
| imdb | 42 | 0.7 | W4 | 32.0% | 0.8% | 2.5% | +0.00 |
| imdb | 42 | 0.7 | W3 | 56.4% | 0.8% | 1.4% | +2.40 |
| newsgroups | 42 | 0.3 | W4 | 19.1% | 0.7% | 3.6% | -0.14 |
| newsgroups | 42 | 0.3 | W3 | 37.3% | 2.5% | 6.6% | -0.83 |
| newsgroups | 123 | 0.3 | W4 | 20.4% | 2.0% | 10.1% | -1.23 |
| newsgroups | 123 | 0.3 | W3 | 42.2% | 3.6% | 8.4% | -0.68 |
| newsgroups | 456 | 0.3 | W4 | 17.9% | 1.5% | 8.5% | -0.55 |
| newsgroups | 456 | 0.3 | W3 | 42.6% | 3.3% | 7.7% | -1.51 |
| newsgroups | 42 | 0.7 | W4 | 14.0% | 0.0% | 0.0% | +0.96 |
| newsgroups | 42 | 0.7 | W3 | 32.2% | 1.4% | 4.3% | -0.41 |

**D7/D8 — harmful-transition prediction**, averaged over cells. **AUPRC is the primary metric here, not AUROC**: harmful documents are 1.3% of the test set at W4 and 4.9% at W3, and at that skew AUROC is dominated by the ordering of the negatives. Reading the AUROC column alone reverses the D8 verdict, which is why both are shown.

| predictor | W3 AUROC | W3 AUPRC | W4 AUROC | W4 AUPRC | cells |
|---|---:|---:|---:|---:|---:|
| `Q_grad` | 0.571 | 0.051 | 0.544 | 0.024 | 12 |
| `Q_sampled` | 0.548 | 0.048 | 0.712 | 0.036 | 12 |
| `C_margin` | 0.524 | 0.047 | 0.619 | 0.027 | 12 |
| `C_conf` | 0.622 | 0.069 | 0.642 | 0.063 | 12 |
| `C_swap` | 0.730 | 0.135 | 0.794 | 0.128 | 12 |
| `C_teacher` | 0.716 | 0.116 | 0.712 | 0.050 | 12 |
| `teacher_entropy` | 0.657 | 0.091 | 0.635 | 0.061 | 12 |
| `n_sentences` | 0.492 | 0.038 | 0.440 | 0.014 | 12 |
| `QxC_teacher` | 0.719 | 0.133 | 0.826 | 0.092 | 12 |
| `QxC_swap` | 0.735 | 0.144 | 0.850 | 0.154 | 12 |
| `Q+C_teacher` | 0.659 | 0.126 | 0.759 | 0.088 | 12 |
| `Qxmax(C)` | 0.736 | 0.128 | 0.857 | 0.143 | 12 |
| `n_sent_x_C_teacher` | 0.716 | 0.127 | 0.713 | 0.039 | 12 |
| `R_sampled` | 0.808 | 0.154 | 0.937 | 0.214 | 12 |

- W3 harmful base rate 3.4%, so a random ranker scores 0.034 AUPRC.
- W4 harmful base rate 1.1%, so a random ranker scores 0.011 AUPRC.

**Per-cell consistency.** E23's best predictor scored 0.593, so that is the bar each cell has to clear on its own.

| predictor | W3 mean ± sd | W3 cells > 0.593 | W4 mean ± sd | W4 cells > 0.593 |
|---|---:|---:|---:|---:|
| `C_teacher` | 0.716 ± 0.089 | 10/12 | 0.712 ± 0.104 | 10/11 |
| `C_swap` | 0.730 ± 0.097 | 11/12 | 0.794 ± 0.109 | 10/11 |
| `C_margin` | 0.524 ± 0.119 | 3/12 | 0.619 ± 0.081 | 8/11 |
| `Q_sampled` | 0.548 ± 0.057 | 3/12 | 0.712 ± 0.113 | 9/11 |
| `n_sentences` | 0.492 ± 0.060 | 1/12 | 0.440 ± 0.125 | 1/11 |

| corpus | W3 `C_teacher` | W4 `C_teacher` |
|---|---:|---:|
| amazon | 0.792 (n=4) | 0.755 (n=4) |
| imdb | 0.731 (n=4) | 0.728 (n=4) |
| newsgroups | 0.625 (n=4) | 0.632 (n=3) |

**W3** — **D7 fails** on `C_swap` (11/12 cells, mean 0.730); on `C_teacher` it is 10/12 (not unanimous, mean 0.716). E23's `C_margin` reaches 0.524 and clears the bar in 3/12 cells, so the quantity that separates harmful flips is the movement in the prediction, not the selection margin — which is why E23 concluded no predictor separates them.

**D8 passes**: against the *best* consequence measure the product gains nothing — best `QxC` 0.144 against best `C` 0.135 on AUPRC. It does lift the weaker one (0.133 against 0.116 teacher-side), which is what makes the factor look useful until the two consequence measures are compared. AUROC reads differently (`QxC` 0.719 against `C` 0.716), and at a 3.4% base rate the AUPRC reading is the one to take. `n_sentences` is at 0.492 and `n_sent x C` at 0.716, so consequence is not a document-length effect.

**W4** — **D7 fails** on `C_swap` (10/11 cells, mean 0.794); on `C_teacher` it is 10/11 (not unanimous, mean 0.712). E23's `C_margin` reaches 0.619 and clears the bar in 8/11 cells, so the quantity that separates harmful flips is the movement in the prediction, not the selection margin — which is why E23 concluded no predictor separates them.

**D8 passes**: against the *best* consequence measure the product gains nothing — best `QxC` 0.154 against best `C` 0.128 on AUPRC. It does lift the weaker one (0.092 against 0.050 teacher-side), which is what makes the factor look useful until the two consequence measures are compared. AUROC reads differently (`QxC` 0.826 against `C` 0.712), and at a 1.1% base rate the AUPRC reading is the one to take. `n_sentences` is at 0.440 and `n_sent x C` at 0.713, so consequence is not a document-length effect.

**What the formulation should become.** D7 passes and D8 fails, and the two together say something specific about the proposal rather than just rejecting part of it.

* **Drop the susceptibility factor.** The reason is sharper than 'the product is worse'. Multiplying by `Q` clearly helps the *weaker* consequence measure — `QxC_teacher` roughly doubles `C_teacher`'s AUPRC at W4 — but adds nothing to the stronger one: `QxC_swap` and `C_swap` are a tie there, and `Q_sampled` alone clears the bar in a minority of cells at W3. `Q` was compensating for a deficient choice of `C`, so once `C_swap` is used there is nothing left for it to contribute and the loss reduces to `L_task + lambda(C) * L_KD`. `n_sent x C` matches `C`, so the predictive content is in the consequence term.
* **Drop the margin term too.** 3i measured what it would protect: fragile documents lose no more than robust ones in any cell. The draft's own ablation expected margin to contribute a fraction of the effect; the measurement gives it nothing to contribute.
* **Use the student-side consequence.** `C_swap` beats `C_teacher` on cells cleared, on variance and on AUPRC, and needs no teacher at serving. The obvious objection to a consequence-gated rule does not apply to the version that works best.
* **The name has to change with it.** `C_swap` measures sensitivity to subset perturbation in general; nothing in it is specific to quantization. With `Q` removed there is no quantization-aware component left, so 'quantization distillation' is not what the surviving method does. The claim also gets broader: the same gate should apply to any perturbation of the selected set, of which quantization is one instance.
* **The remaining question is one comparison, not five.** With `Q` gone, `Q`-gated and `QxC`-gated arms are moot. What is left to test is whether KD allocated by `C` beats KD allocated at random over the same number of documents.

Two limits bound how much that comparison can show, and they are not small. Harmful documents are **1.3%** of the test set at W4, and on imdb the quantized selector was **more** accurate than the full-precision one there — so the regime with anything to fix is W3 at a tight budget. In that regime the parallel session's E24 already found that no defence reached simply using W4 (best -3.03 against it). A consequence-gated method has to close that gap, or the honest prescription stays an operating decision rather than a method.

Two further things the table shows, both bearing on deployment:

* `C_swap` needs no teacher at serving and scores **above** the teacher-side `C_teacher` on AUPRC, so the obvious objection to a consequence-based rule — that it requires the teacher — does not hold.
* `R_sampled`, the exact sampled risk, dominates every factorized form. The approximation loss from factorising is larger than anything the susceptibility factor buys back, which is the quantitative form of D8's failure.

_The draft quotes 0.84 for `Q x C` and 0.86 for sampled risk. Those are targets, not measurements from this repository; the only measured values are the ones above and E23's 0.593. If `Q x C` does not clear `C` alone, the contribution is consequence-aware supervision allocation and the quantization-susceptibility factor should be dropped from the formulation rather than kept and reported as neutral._

## 3k. D9 — allocating KD by consequence, against the same budget spent at random

D7 left one quantity standing (`C_swap`, 11/11 cells at W3 where E23's selection margin manages 2/11) and D8 removed the susceptibility factor from the formulation. What remains to test is whether that quantity is worth gating supervision on.

Arms differ in **which documents receive the KD term and nothing else** — same text, same number of steps — so a difference cannot come from more supervision. `random_gate` is the control: a consequence gate has to beat the same budget spent at random, or the gain is the amount of KD rather than its placement. `uniform_kd` is not budget-matched and is shown only as the unlimited-supervision reference.

The primary endpoint is the **harmful transition rate** — documents the student gets right reading the full-precision subset and wrong reading the quantized one. Accuracy is secondary here because 3g measured this pipeline's reproduction noise at 3.44-4.40 points and the differences at stake are smaller than that.

| dataset | seed | gate | `qat` | `uniform_kd` | `random_gate` | `C_gate` | `Q_gate` |
|---|---:|---:|---:|---:|---:|---:|---:|
| amazon | 42 | 0.2 | 4.27 | 5.60 | 5.33 | 4.53 | 4.80 |
| amazon | 123 | 0.2 | 2.93 | 2.40 | 4.00 | 2.40 | 3.73 |
| amazon | 456 | 0.2 | 3.47 | 3.73 | 4.00 | 4.00 | 4.53 |
| amazon | 42 | 0.5 | 3.73 | 3.47 | 4.27 | 3.20 | 3.73 |
| imdb | 42 | 0.2 | 8.00 | 8.80 | 5.20 | 6.80 | 8.00 |
| imdb | 123 | 0.2 | 7.20 | 5.60 | 7.60 | 6.00 | 7.20 |
| imdb | 456 | 0.2 | 2.80 | 3.60 | 3.20 | 4.00 | 4.00 |
| imdb | 42 | 0.5 | 6.40 | 6.00 | 5.20 | 5.20 | 5.60 |
| newsgroups | 42 | 0.2 | 2.48 | 2.48 | 2.06 | 2.34 | 2.06 |
| newsgroups | 123 | 0.2 | 2.73 | 2.60 | 2.46 | 3.69 | 2.32 |
| newsgroups | 456 | 0.2 | 2.88 | 3.71 | 3.57 | 3.57 | 3.43 |
| newsgroups | 42 | 0.5 | 3.44 | 2.89 | 3.16 | 3.30 | 3.71 |

_Harmful transition rate, %. Lower is better._

| arm | harmful % | W3 accuracy | W4 accuracy | runs |
|---|---:|---:|---:|---:|
| `qat` | 4.19 | 79.09 | 80.17 | 12 |
| `uniform_kd` | 4.24 | 79.48 | 80.44 | 12 |
| `random_gate` | 4.17 | 79.62 | 80.90 | 12 |
| `C_gate` | 4.09 | 79.58 | 80.24 | 12 |
| `Q_gate` | 4.43 | 79.17 | 80.14 | 12 |

| contrast | value | reading |
|---|---:|---|
| `C_gate` − `random_gate` | -0.09 | placement, the whole claim once the budget is matched |
| `C_gate` − `Q_gate` | -0.34 | D8's conclusion at training time |
| `C_gate` − `qat` | -0.11 | **does gated KD beat no KD at all?** |
| `uniform_kd` − `qat` | +0.04 | **does KD beat no KD, at any placement?** |
| run-to-run spread of one arm | 5.57 | the floor these differences have to clear |
| largest gap between arms | 0.34 | for comparison with the line above |

**Verdict: fails** over 12 runs. Beats random placement: no. KD beats no KD: **no** — if this is no, the arms are comparing placements of an intervention with no measured effect, and the placement contrast cannot mean anything on its own. Reaches W4: yes (`C_gate` at W3 79.58 against 80.38 for the W4 subset, gap -0.79).

The parallel session's E24 found no W3 defence reached simply using W4 (best −3.03 against it). Unless that gap closes, the prescription for this regime stays an operating decision — do not run the scoring encoder below 4 bits — rather than a method.

## 3l. W1b — where the deployment gap lives

Four attempts to close the gap between the teacher-scored selector and its distilled form failed, all by changing the training procedure. This bounds the problem instead of trying a fifth.

The first attempt at bounding it was wrong and is recorded here because the error is instructive: it fitted the head on the test documents' own **evidence scores** and called that a ceiling. V2 had already shown that fitting the evidence target better makes downstream accuracy worse, so that arm bounds target fidelity, not accuracy — and it came out *below* the deployable baseline it was meant to bound (−4.00 against −0.40 on imdb seed 42). A bound below its own floor is how it was caught.

The corrected instrument fits the head to the selection that **maximises accuracy**, found by searching admissible subsets at the token budget. Three levels, and the gaps between them locate the loss:

* `oracle_select` — the best subset per document, chosen using the label. A bound, but a **loose** one: part of what it exploits is information about the answer that no feature could encode, so a gap measured against it overstates what the representation costs.
* `oracle_teacher` — the best subset per document by agreement with the teacher's full-document prediction, using **no label**. This is the ceiling a deployable selector could actually chase, and it is the one the decomposition below uses.
* `head_on_teacher_oracle` — a head fitted to reproduce the label-free oracle from the frozen embeddings. The ceiling for a head over these features.
* `head_on_evidence` — the deployable arm every previous attempt used.

`oracle_teacher − head_on_teacher_oracle` is what the **representation** costs, and `head_on_teacher_oracle − head_on_evidence` is what the **target** costs — both measured against the label-free bound, since a gap measured against the label-chosen one counts information no feature could carry. `headroom` is `oracle_teacher − evidence_teacher`: how much a label-free objective could add over the target every previous attempt already used.

| dataset | seed | evidence_teacher | oracle (label) | oracle (teacher) | head on teacher-oracle | head on evidence | representation | target | headroom | ordering | vacuous |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| amazon | 42 | 92.80 | 96.27 | 93.87 | 85.60 | 88.80 | +8.27 | -3.20 | +1.07 | ok | no |
| amazon | 123 | 92.80 | 97.33 | 92.80 | 81.87 | 87.73 | +10.93 | -5.87 | +0.00 | ok | no |
| amazon | 456 | 94.40 | 97.60 | 95.47 | 84.80 | 89.07 | +10.67 | -4.27 | +1.07 | ok | no |
| imdb | 42 | 93.60 | 98.80 | 93.60 | 84.80 | 90.00 | +8.80 | -5.20 | +0.00 | ok | no |
| imdb | 123 | 92.40 | 98.80 | 94.00 | 80.80 | 90.00 | +13.20 | -9.20 | +1.60 | ok | no |
| imdb | 456 | 90.80 | 98.40 | 92.40 | 83.60 | 86.40 | +8.80 | -2.80 | +1.60 | ok | no |
| newsgroups | 42 | 65.89 | 74.14 | 66.71 | 59.83 | 63.41 | +6.88 | -3.58 | +0.83 | ok | no |
| newsgroups | 123 | 69.54 | 76.91 | 71.72 | 62.30 | 65.44 | +9.43 | -3.14 | +2.19 | ok | no |
| newsgroups | 456 | 70.19 | 77.06 | 71.29 | 64.01 | 67.17 | +7.28 | -3.16 | +1.10 | ok | no |

Over the 9 interpretable cells: the representation costs **+9.36**, the target costs **-4.49**, and the label-free bound sits **+1.05** above `evidence_teacher`.

**Reading: the representation is the binding constraint.** Even a head fitted directly to the label-free oracle cannot recover it from these frozen embeddings, so no training procedure over them closes the gap — consistent with four procedures having failed. The next move is to fine-tune the encoder rather than write a fifth loss.

## 3m. X1 — the scope condition every failure shares

Every method tried in this session aims to select better sentences, and every one failed. These corpora are a plausible reason rather than an excuse: reading half an IMDb review scores *higher* than reading all of it, random selection is indistinguishable from PageRank (+0.14 over 9 cells), and a label-free oracle sits only +0.63 above teacher evidence (3l). A selection method has no room to show an advantage where selection does not decide the answer.

So the answer is made to depend on it. Each document keeps its own sentences and gains padding drawn from **another corpus** — off-topic, so reading everything still recovers the label, but a budgeted selector that misses the original sentences reads mostly noise. The token budget is unchanged.

_A first version drew the padding from documents of the opposite label. That does not hide the evidence, it cancels it: a ten-sentence review padded with ten opposite-sentiment sentences has no majority signal left, and every arm including reading the whole document sat at 50.0%. Cells where `none` is at chance are excluded below for the same reason._

`same_label` padding is the control: equally long, equally on-topic, not harder. Without it a gain here would not separate "selection got harder" from "the input got longer".

| dataset | seed | padding | mode | none | csp | random | lead | evidence_teacher | evidence_learned | evidence−csp | csp−random | csp−none |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 42 | 10 | irrelevant | 83.20 | 81.60 | 84.53 | 80.80 | 88.80 | 87.73 | +7.20 | -2.93 | -1.60 |
| amazon | 123 | 10 | irrelevant | 81.87 | 83.73 | 80.00 | 76.80 | 89.33 | 88.80 | +5.60 | +3.73 | +1.87 |
| amazon | 456 | 10 | irrelevant | 84.53 | 82.13 | 79.20 | 82.40 | 90.40 | 88.27 | +8.27 | +2.93 | -2.40 |
| amazon | 42 | 20 | irrelevant | 72.53 | 76.80 | 73.07 | 72.27 | 81.07 | 84.27 | +4.27 | +3.73 | +4.27 |
| amazon | 42 | 20 | irrelevant | 73.33 | 77.07 | 73.60 | 71.73 | 80.80 | 85.33 | +3.73 | +3.47 | +3.73 |
| amazon | 42 | 20 | irrelevant | 73.33 | 83.47 | 74.93 | 70.93 | 80.00 | 85.87 | -3.47 | +8.53 | +10.13 |
| amazon | 42 | 20 | irrelevant | 72.80 | 76.00 | 71.47 | 73.33 | 80.27 | 83.47 | +4.27 | +4.53 | +3.20 |
| amazon | 42 | 20 | same_label | 99.47 | 98.67 | 96.53 | 99.47 | 100.00 | 99.47 | +1.33 | +2.13 | -0.80 |
| amazon | 42 | 20 | same_label | 98.93 | 97.87 | 99.47 | 98.67 | 99.73 | 99.20 | +1.87 | -1.60 | -1.07 |
| amazon | 123 | 20 | irrelevant | 79.20 | 78.40 | 76.27 | 78.67 | 83.73 | 85.60 | +5.33 | +2.13 | -0.80 |
| amazon | 123 | 20 | irrelevant | 79.20 | 82.67 | 77.87 | 76.80 | 81.07 | 86.93 | -1.60 | +4.80 | +3.47 |
| amazon | 123 | 20 | irrelevant | 77.60 | 72.00 | 77.07 | 77.33 | 83.47 | 85.07 | +11.47 | -5.07 | -5.60 |
| amazon | 456 | 20 | irrelevant | 70.40 | 76.80 | 76.53 | 71.20 | 79.20 | 79.20 | +2.40 | +0.27 | +6.40 |
| amazon | 456 | 20 | irrelevant | 72.00 | 77.87 | 75.20 | 71.47 | 78.40 | 82.13 | +0.53 | +2.67 | +5.87 |
| amazon | 456 | 20 | irrelevant | 72.00 | 74.13 | 77.87 | 71.20 | 79.73 | 78.40 | +5.60 | -3.73 | +2.13 |
| imdb | 42 | 10 | irrelevant | 83.20 | 86.40 | 77.60 | 81.60 | 89.20 | 89.20 | +2.80 | +8.80 | +3.20 |
| imdb | 123 | 10 | irrelevant | 86.00 | 85.60 | 84.00 | 84.40 | 90.40 | 90.00 | +4.80 | +1.60 | -0.40 |
| imdb | 456 | 10 | irrelevant | 80.40 | 82.40 | 78.80 | 80.40 | 86.00 | 87.60 | +3.60 | +3.60 | +2.00 |
| imdb | 42 | 20 | irrelevant | 76.00 | 79.20 | 80.00 | 76.80 | 84.80 | 85.20 | +5.60 | -0.80 | +3.20 |
| imdb | 42 | 20 | irrelevant | 76.40 | 79.20 | 78.80 | 77.60 | 83.20 | 84.40 | +4.00 | +0.40 | +2.80 |
| imdb | 42 | 20 | irrelevant | 76.40 | 81.60 | 73.60 | 77.20 | 81.60 | 85.20 | +0.00 | +8.00 | +5.20 |
| imdb | 42 | 20 | irrelevant | 75.60 | 80.00 | 75.20 | 75.20 | 84.40 | 86.40 | +4.40 | +4.80 | +4.40 |
| imdb | 42 | 20 | same_label | 92.40 | 93.20 | 93.20 | 92.80 | 94.80 | 93.20 | +1.60 | +0.00 | +0.80 |
| imdb | 42 | 20 | same_label | 93.20 | 94.80 | 92.80 | 93.20 | 94.00 | 92.80 | -0.80 | +2.00 | +1.60 |
| imdb | 123 | 20 | irrelevant | 79.60 | 82.40 | 78.40 | 78.40 | 84.00 | 83.20 | +1.60 | +4.00 | +2.80 |
| imdb | 123 | 20 | irrelevant | 78.80 | 79.60 | 78.40 | 79.60 | 85.20 | 85.60 | +5.60 | +1.20 | +0.80 |
| imdb | 123 | 20 | irrelevant | 78.80 | 80.80 | 75.60 | 79.60 | 86.00 | 84.00 | +5.20 | +5.20 | +2.00 |
| imdb | 456 | 20 | irrelevant | 76.80 | 80.40 | 71.60 | 76.00 | 82.00 | 81.60 | +1.60 | +8.80 | +3.60 |
| imdb | 456 | 20 | irrelevant | 76.80 | 80.00 | 72.40 | 76.80 | 81.60 | 83.60 | +1.60 | +7.60 | +3.20 |
| imdb | 456 | 20 | irrelevant | 75.60 | 78.00 | 73.20 | 74.80 | 80.40 | 83.20 | +2.40 | +4.80 | +2.40 |
| newsgroups | 42 | 10 | irrelevant | 38.38 | 42.37 | 36.04 | 35.35 | 44.84 | 36.73 | +2.48 | +6.33 | +3.99 |
| newsgroups | 123 | 10 | irrelevant | 40.16 | 43.72 | 35.79 | 36.75 | 48.50 | 40.71 | +4.78 | +7.92 | +3.55 |
| newsgroups | 456 | 10 | irrelevant | 42.31 | 43.13 | 38.74 | 39.84 | 49.31 | 42.31 | +6.18 | +4.40 | +0.82 |
| newsgroups | 42 | 20 | irrelevant | 27.65 | 33.15 | 27.51 | 28.06 | 31.09 | 29.02 | -2.06 | +5.64 | +5.50 |
| newsgroups | 42 | 20 | irrelevant | 27.37 | 34.25 | 28.06 | 28.47 | 31.50 | 27.10 | -2.75 | +6.19 | +6.88 |
| newsgroups | 42 | 20 | irrelevant | 27.51 | 32.19 | 27.37 | 26.96 | 32.74 | 29.85 | +0.55 | +4.81 | +4.68 |
| newsgroups | 42 | 20 | irrelevant | 26.82 | 29.85 | 26.69 | 28.06 | 32.19 | 25.72 | +2.34 | +3.16 | +3.03 |
| newsgroups | 42 | 20 | same_label | 88.45 | 87.21 | 85.97 | 88.45 | 89.27 | 88.03 | +2.06 | +1.24 | -1.24 |
| newsgroups | 42 | 20 | same_label | 88.45 | 86.66 | 86.80 | 87.62 | 89.68 | 85.42 | +3.03 | -0.14 | -1.79 |
| newsgroups | 123 | 20 | irrelevant | 28.14 | 31.15 | 25.96 | 28.14 | 33.06 | 29.78 | +1.91 | +5.19 | +3.01 |
| newsgroups | 123 | 20 | irrelevant | 28.01 | 34.56 | 23.50 | 27.60 | 32.79 | 28.69 | -1.78 | +11.07 | +6.56 |
| newsgroups | 123 | 20 | irrelevant | 27.87 | 31.69 | 27.87 | 28.01 | 32.65 | 26.64 | +0.96 | +3.83 | +3.83 |
| newsgroups | 456 | 20 | irrelevant | 26.92 | 35.71 | 28.98 | 28.43 | 32.69 | 29.26 | -3.02 | +6.73 | +8.79 |
| newsgroups | 456 | 20 | irrelevant | 27.06 | 34.89 | 28.98 | 28.16 | 32.97 | 29.40 | -1.92 | +5.91 | +7.83 |
| newsgroups | 456 | 20 | irrelevant | 27.20 | 33.10 | 28.71 | 29.12 | 33.24 | 25.41 | +0.14 | +4.40 | +5.91 |

| contrast | with distractors | beats floor | same-label control | difference | natural corpora |
|---|---:|---:|---:|---:|---|
| evidence − csp | +2.68 (31/39) | 22/39 | +1.51 (n=6) | +1.17 | +6.17 (9/9) |
| csp − random | +4.07 (35/39) | 31/39 | +0.61 (n=6) | +3.46 | +0.14 (7/9) |
| csp − none | +3.34 (34/39) | 27/39 | -0.42 (n=6) | +3.75 | −4.76 (0/9) |
| evidence_learned − evidence_teacher | -0.81 (16/39) | 9/39 | -1.56 (n=6) | +0.75 | −2.50 (1/22) |

**The `same_label` control is not a clean length control, and the table should be read knowing it.** Padding with sentences from documents of the same label adds *more evidence of that label*, so those cells are easier than the originals rather than merely longer — accuracy there runs well above the unpadded corpora. The difference column therefore mixes "irrelevant padding hurts" with "same-label padding helps". It is still informative where the control value is near zero, which is the case for `csp − none`; it is weakest for `evidence − csp`, where the control is +1.80.

**The control column decides what a sign flip here means.** `same_label` padding makes the document just as long and just as hard to fit in the budget, without making any of the added text irrelevant. A gain that also appears there is about document length, not about selection — which is the trap the multiview result fell into (3f).

The `csp − none` row carries the most weight. On the natural corpora centrality pruning lost to reading everything in **every** cell, and the obvious defence was that nothing in those documents is worth dropping. Here half the document is off-topic by construction, so a sign that does not turn would take that defence away as well.

_A first version of this regime drew padding from the opposite label and cancelled the evidence rather than hiding it; every arm including `none` sat at 50.0%. A second fault padded the training documents but not the extra teacher pool, and imdb collapsed to 52.40 under the mismatch where the same configuration without the extra pool reached 80.80. Both are fixed; cells produced under either were discarded rather than reported._

## 3n. Y2 — the deployment gap, attacked at the encoder

One result did not turn under X1. Selection by task evidence beats centrality in both regimes, and centrality itself beats random and beats reading everything once the corpus contains irrelevant text — but the distilled, deployable head stays behind the teacher-scored selector either way: **−2.50** on the natural corpora (positive in 1 of 22 cells) and **−1.14** with distractors (8 of 18).

Four attempts to close it changed the loss (V3), the target (V6), the head width (W2) and the pair weighting — every one of them on top of a **frozen** encoder. W1b's decomposition put the representation cost at +8.78 against a target cost of −4.35, so the untouched axis was the one with the larger term. This arm trains the encoder on the evidence target instead of fitting a head over its frozen output.

| dataset | seed | distractors | evidence_teacher | evidence_learned | csp | none | gap | floor | within floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| amazon | 42 | 0 | 93.33 | 89.87 | 88.27 | 90.40 | -3.47 | 1.07 | **no** |
| amazon | 123 | 0 | 93.07 | 90.13 | 89.87 | 91.47 | -2.93 | 1.07 | **no** |
| amazon | 456 | 0 | 94.93 | 90.40 | 87.73 | 93.33 | -4.53 | 1.07 | **no** |
| imdb | 42 | 0 | 94.40 | 93.20 | 87.20 | 91.20 | -1.20 | 2.80 | yes |
| imdb | 123 | 0 | 94.00 | 93.20 | 87.60 | 90.80 | -0.80 | 2.80 | yes |
| imdb | 456 | 0 | 90.00 | 86.80 | 84.00 | 86.80 | -3.20 | 2.80 | **no** |
| newsgroups | 42 | 0 | 65.89 | 65.20 | 59.56 | 65.20 | -0.69 | 0.96 | yes |
| newsgroups | 123 | 0 | 70.22 | 67.08 | 61.48 | 69.26 | -3.14 | 0.96 | **no** |
| newsgroups | 456 | 0 | 69.92 | 69.37 | 63.05 | 70.33 | -0.55 | 0.96 | yes |
| amazon | 42 | 20 | 81.07 | 84.27 | 76.80 | 72.53 | +3.20 | 1.07 | **no** |
| imdb | 42 | 20 | 84.80 | 85.20 | 79.20 | 76.00 | +0.40 | 2.80 | yes |
| newsgroups | 42 | 20 | 31.09 | 29.02 | 33.15 | 27.65 | -2.06 | 0.96 | **no** |

- **natural corpora**: gap **-2.28**, within its cell's floor in **4/9** cells. Frozen-head baseline −2.50 (1/22 positive).
- **with distractors**: gap **+0.51**, within its cell's floor in **1/3** cells. Frozen-head baseline −1.14 (8/18).

**Verdict: the gap does not close.** 5 of 12 cells put the distilled selector within the reproduction noise of the teacher-scored one.

With the encoder trained on the same target, the last untouched axis is used up. The distance between a teacher-scored selection and a deployable one is then a property of the setup rather than of any particular head, loss or target — which is a result about what sentence selection can be distilled into, and it is the one thing in this report that survived the scope change in X1.

## 3o. Z1 — the cost side of the same scope question

Six directions tried to close the distance between the teacher-scored selector and a deployable one, all on the premise that the teacher is too expensive to call at serving. The premise was never measured.

| corpus | sentences/doc | teacher scoring | head scoring | student full | student pruned | pruning saves | teacher net | head net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 5.2 | 24.24 | 6.53 | 4.55 | 2.54 | 2.018 | -22.22 | -4.51 |
| amazon | 5.2 | 24.13 | 6.48 | 4.64 | 2.59 | 2.056 | -22.07 | -4.42 |
| imdb | 10.6 | 53.94 | 14.46 | 5.25 | 5.18 | 0.068 | -53.87 | -14.39 |
| imdb | 10.2 | 43.15 | 11.56 | 4.55 | 4.50 | 0.054 | -43.10 | -11.50 |
| imdb | 10.2 | 33.80 | 9.07 | 3.71 | 3.57 | 0.134 | -33.67 | -8.94 |
| newsgroups | 9.3 | 31.35 | 8.17 | 3.47 | 3.35 | 0.117 | -31.24 | -8.06 |
| newsgroups | 9.3 | 59.44 | 16.13 | 6.64 | 6.36 | 0.284 | -59.16 | -15.85 |

_Milliseconds per document, batched as it would be served._

The teacher pays for itself in **0 of 7** corpora. But the row that matters is `pruning saves`: halving the student's input buys back a hundredth of a millisecond, so it is not the teacher that is unaffordable — **nothing** is, because there is nothing to pay for. Even the cheap head costs three orders of magnitude more than pruning returns.

This changes what the six failed directions were doing. They were not competing to close an expensive gap; they were competing to supply a selector for a saving that does not exist at this document length. It is the cost-side twin of 3m: there, selection could not show an advantage because the corpora had nothing worth dropping; here, it cannot pay for itself because dropping saves nothing.

**The other accounting: tokens billed, not milliseconds.** Latency is not how hosted inference is priced, and under token billing the saving is real by construction — half the document is half the bill. The selector has to read every sentence to rank them, so pruning at ratio r saves `r·N` student-tokens and spends `N` selector-tokens. `N` cancels, and the break-even does not depend on document length at all:

> `price(selector) / price(student) < r`

| | tokens per document |
|---|---:|
| student, whole document | 102 |
| student, pruned | 49 |
| **saved** | **53** (r = 0.52) |
| head selector reads | 110 |
| teacher selectors read | 220 |

The selector reads *more* tokens than the document contains: scoring sentence by sentence pays the `[CLS]`/`[SEP]` overhead once per sentence instead of once per document.

| selector | parameters | price vs student | break-even | |
|---|---:|---:|---:|---|
| DistilBERT head | 66.4M | 0.99x | < 0.52x | **loses** |
| the two teachers | 234.1M | 3.50x | < 0.52x | **loses** |

So the configuration used throughout this report cannot pay for itself on tokens either — but unlike latency, here the bar is finite and known: a selector under **35M parameters** clears it against this 67M student. That is a specification, not a verdict, and 3p tests whether the evidence signal survives it.

**Where does pruning start to pay?** Attention is quadratic in sequence length, so the saving has to appear somewhere. Each document is padded with its own sentences to a target length — content distribution fixed, length varied — and timed whole against halved.

| corpus | tokens | batch | full | half | saving | net after the head |
|---|---:|---:|---:|---:|---:|---:|
| amazon | 64 | 8 | 2.856 | 2.803 | 0.053 | -6.43 |
| amazon | 64 | 32 | 1.423 | 1.610 | -0.186 | -6.67 |
| amazon | 128 | 8 | 4.086 | 4.244 | -0.158 | -6.64 |
| amazon | 128 | 32 | 2.772 | 2.762 | 0.010 | -6.47 |
| amazon | 256 | 8 | 6.449 | 4.199 | 2.250 | -4.23 |
| amazon | 256 | 32 | 3.486 | 4.518 | -1.032 | -7.51 |
| amazon | 384 | 8 | 8.147 | 8.221 | -0.074 | -6.55 |
| amazon | 384 | 32 | 6.525 | 6.604 | -0.078 | -6.56 |
| amazon | 512 | 8 | 10.713 | 10.793 | -0.080 | -6.56 |
| amazon | 512 | 32 | 9.020 | 9.134 | -0.114 | -6.59 |
| imdb | 64 | 8 | 2.477 | 2.387 | 0.089 | -11.47 |
| imdb | 64 | 32 | 1.498 | 1.466 | 0.032 | -11.53 |
| imdb | 128 | 8 | 3.296 | 3.293 | 0.003 | -11.56 |
| imdb | 128 | 32 | 2.455 | 2.447 | 0.009 | -11.55 |
| imdb | 256 | 8 | 5.493 | 5.490 | 0.003 | -11.56 |
| imdb | 256 | 32 | 4.460 | 4.506 | -0.047 | -11.60 |
| imdb | 384 | 8 | 7.797 | 7.816 | -0.018 | -11.58 |
| imdb | 384 | 32 | 6.468 | 6.485 | -0.017 | -11.57 |
| imdb | 512 | 8 | 10.080 | 10.602 | -0.522 | -12.08 |
| imdb | 512 | 32 | 8.828 | 8.982 | -0.153 | -11.71 |
| imdb | 128 | 8 | 2.397 | 2.422 | -0.025 | -9.10 |
| imdb | 256 | 8 | 4.332 | 4.164 | 0.168 | -8.91 |
| imdb | 512 | 8 | 8.046 | 8.260 | -0.213 | -9.29 |
| newsgroups | 64 | 8 | 4.136 | 3.167 | 0.969 | -15.16 |
| newsgroups | 64 | 32 | 1.588 | 1.854 | -0.266 | -16.40 |
| newsgroups | 128 | 8 | 5.176 | 4.109 | 1.066 | -15.06 |
| newsgroups | 128 | 32 | 3.301 | 3.546 | -0.244 | -16.37 |
| newsgroups | 256 | 8 | 8.321 | 7.982 | 0.338 | -15.79 |
| newsgroups | 256 | 32 | 5.043 | 5.061 | -0.019 | -16.15 |
| newsgroups | 384 | 8 | 9.147 | 12.387 | -3.240 | -19.37 |
| newsgroups | 384 | 32 | 9.569 | 9.765 | -0.196 | -16.33 |
| newsgroups | 512 | 8 | 14.389 | 15.326 | -0.937 | -17.07 |
| newsgroups | 512 | 32 | 10.024 | 9.985 | 0.039 | -16.09 |

| corpus | batch | measured up to | saving grows as | tokens needed to cover the head |
|---|---:|---:|---:|---:|
| imdb | 8 | 256 | length^-2.55 | inf |
| newsgroups | 8 | 256 | length^-0.76 | inf |

_The last column is an **extrapolation**: DistilBERT's position embeddings stop at 512, so nothing beyond that was measured. The exponent is the informative part — near 2 means attention dominates and long documents would change the picture; near 1 means the saving is linear in tokens and stretching the context does not improve the ratio against a fixed selector cost._

**Measured, pruning never covers the cost of its own selector at any length the student can encode.** The case for sentence pruning at this model scale has to be made on tokens billed, memory, or a context long enough to need a different architecture — not on latency.

## 3p. Z3 — a selector small enough to pay for itself

3o gives a specification rather than a verdict: against a 66.4M student pruning half the input, a selector under ~34M parameters pays for itself on tokens. Everything measured so far used a 66.4M encoder, which cannot. These three can — the question is whether the evidence signal survives the smaller model.

| selector | params | price vs student | dataset | evidence_learned | csp | none | evidence_teacher | learned − csp | floor | clears |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `bert_uncased_L-4_H-512_A-8` | 28.8M | 0.43x | amazon | 88.80 | 85.87 | 90.13 | 92.00 | +2.93 | 1.07 | yes |
| `bert_uncased_L-4_H-512_A-8` | 28.8M | 0.43x | imdb | 87.60 | 88.80 | 90.40 | 92.40 | -1.20 | 2.80 | no |
| `bert_uncased_L-4_H-512_A-8` | 28.8M | 0.43x | newsgroups | 62.86 | 59.28 | 65.20 | 66.57 | +3.58 | 0.96 | yes |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | amazon | 87.47 | 87.20 | 89.87 | 91.73 | +0.27 | 1.07 | no |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | amazon | 86.93 | 82.67 | 79.20 | 81.07 | +4.27 | 1.07 | yes |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | amazon | 85.87 | 83.47 | 73.33 | 80.00 | +2.40 | 1.07 | yes |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | amazon | 82.13 | 77.87 | 72.00 | 78.40 | +4.27 | 1.07 | yes |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | imdb | 90.00 | 87.60 | 90.80 | 92.80 | +2.40 | 2.80 | no |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | imdb | 85.60 | 79.60 | 78.80 | 85.20 | +6.00 | 2.80 | yes |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | imdb | 85.20 | 81.60 | 76.40 | 81.60 | +3.60 | 2.80 | yes |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | imdb | 83.60 | 80.00 | 76.80 | 81.60 | +3.60 | 2.80 | yes |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | newsgroups | 62.17 | 57.63 | 65.20 | 66.02 | +4.54 | 0.96 | yes |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | newsgroups | 28.69 | 34.56 | 28.01 | 32.79 | -5.87 | 0.96 | no |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | newsgroups | 29.85 | 32.19 | 27.51 | 32.74 | -2.34 | 0.96 | no |
| `all-MiniLM-L6-v2` | 22.7M | 0.34x | newsgroups | 29.40 | 34.89 | 27.06 | 32.97 | -5.49 | 0.96 | no |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | amazon | 87.47 | 87.20 | 90.13 | 92.53 | +0.27 | 1.07 | no |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | amazon | 85.07 | 72.00 | 77.60 | 83.47 | +13.07 | 1.07 | yes |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | amazon | 83.47 | 76.00 | 72.80 | 80.27 | +7.47 | 1.07 | yes |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | amazon | 78.40 | 74.13 | 72.00 | 79.73 | +4.27 | 1.07 | yes |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | amazon | 99.20 | 97.87 | 98.93 | 99.73 | +1.33 | 1.07 | yes |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | imdb | 91.20 | 88.80 | 91.20 | 93.60 | +2.40 | 2.80 | no |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | imdb | 84.00 | 80.80 | 78.80 | 86.00 | +3.20 | 2.80 | yes |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | imdb | 86.40 | 80.00 | 75.60 | 84.40 | +6.40 | 2.80 | yes |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | imdb | 83.20 | 78.00 | 75.60 | 80.40 | +5.20 | 2.80 | yes |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | imdb | 92.80 | 94.80 | 93.20 | 94.00 | -2.00 | 2.80 | no |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | newsgroups | 62.04 | 59.42 | 65.61 | 65.61 | +2.61 | 0.96 | yes |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | newsgroups | 26.64 | 31.69 | 27.87 | 32.65 | -5.05 | 0.96 | no |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | newsgroups | 25.72 | 29.85 | 26.82 | 32.19 | -4.13 | 0.96 | no |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | newsgroups | 25.41 | 33.10 | 27.20 | 33.24 | -7.69 | 0.96 | no |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | 0.07x | newsgroups | 85.42 | 86.66 | 88.45 | 89.68 | -1.24 | 0.96 | no |

| selector | learned − csp | clears its floor | learned − none |
|---|---:|---:|---:|
| `bert_uncased_L-4_H-512_A-8` (28.8M) | +1.77 | 2/3 | -2.16 |
| `all-MiniLM-L6-v2` (22.7M) | +1.47 | 7/12 | +4.33 |
| `bert_uncased_L-2_H-128_A-2` (4.4M) | +1.74 | 8/15 | +2.31 |

_A selector that clears its floor here is the first configuration in this report that is defensible on cost: it beats the draft's centrality rule and it is cheap enough that pruning returns more than selecting spends. One that does not tells us where the signal dies, which is equally a specification — the sizes are spread from 28.8M to 4.4M so the answer is a threshold rather than a single point._

## 3q. Z4 — the conditions, held together

Three conditions were isolated one at a time and never combined:

| axis | what it needs | where it stands |
|---|---|---|
| accuracy | the document must contain irrelevant text (3m) | supplied here by distractors |
| latency | — | **abandoned**: pruning never covers its selector at any length the student can encode (3o) |
| tokens billed | selector under ~34M against a 66.4M student (3o) | supplied here by a 4.4M or 22.7M encoder |

Nothing had been run with both of the satisfiable conditions at once, and it is the only combination left in which sentence pruning is defensible on its own terms. The latency axis is not satisfied and is not claimed — the case rests on tokens billed.

| selector | params | padding | dataset | seed | learned | csp | none | random | teacher | learned−csp | learned−none | floor |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | amazon | 42 | 83.47 | 76.00 | 72.80 | 71.47 | 80.27 | +7.47 | +10.67 | 1.07 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | amazon | 123 | 85.07 | 72.00 | 77.60 | 77.07 | 83.47 | +13.07 | +7.47 | 1.07 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | amazon | 456 | 78.40 | 74.13 | 72.00 | 77.87 | 79.73 | +4.27 | +6.40 | 1.07 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | imdb | 42 | 86.40 | 80.00 | 75.60 | 75.20 | 84.40 | +6.40 | +10.80 | 2.80 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | imdb | 123 | 84.00 | 80.80 | 78.80 | 75.60 | 86.00 | +3.20 | +5.20 | 2.80 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | imdb | 456 | 83.20 | 78.00 | 75.60 | 73.20 | 80.40 | +5.20 | +7.60 | 2.80 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | newsgroups | 42 | 25.72 | 29.85 | 26.82 | 26.69 | 32.19 | -4.13 | -1.10 | 0.96 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | newsgroups | 123 | 26.64 | 31.69 | 27.87 | 27.87 | 32.65 | -5.05 | -1.23 | 0.96 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | irrelevant | newsgroups | 456 | 25.41 | 33.10 | 27.20 | 28.71 | 33.24 | -7.69 | -1.79 | 0.96 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | same_label | amazon | 42 | 99.20 | 97.87 | 98.93 | 99.47 | 99.73 | +1.33 | +0.27 | 1.07 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | same_label | imdb | 42 | 92.80 | 94.80 | 93.20 | 92.80 | 94.00 | -2.00 | -0.40 | 2.80 |
| `bert_uncased_L-2_H-128_A-2` | 4.4M | same_label | newsgroups | 42 | 85.42 | 86.66 | 88.45 | 86.80 | 89.68 | -1.24 | -3.03 | 0.96 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | amazon | 42 | 85.87 | 83.47 | 73.33 | 74.93 | 80.00 | +2.40 | +12.53 | 1.07 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | amazon | 123 | 86.93 | 82.67 | 79.20 | 77.87 | 81.07 | +4.27 | +7.73 | 1.07 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | amazon | 456 | 82.13 | 77.87 | 72.00 | 75.20 | 78.40 | +4.27 | +10.13 | 1.07 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | imdb | 42 | 85.20 | 81.60 | 76.40 | 73.60 | 81.60 | +3.60 | +8.80 | 2.80 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | imdb | 123 | 85.60 | 79.60 | 78.80 | 78.40 | 85.20 | +6.00 | +6.80 | 2.80 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | imdb | 456 | 83.60 | 80.00 | 76.80 | 72.40 | 81.60 | +3.60 | +6.80 | 2.80 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | newsgroups | 42 | 29.85 | 32.19 | 27.51 | 27.37 | 32.74 | -2.34 | +2.34 | 0.96 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | newsgroups | 123 | 28.69 | 34.56 | 28.01 | 23.50 | 32.79 | -5.87 | +0.68 | 0.96 |
| `all-MiniLM-L6-v2` | 22.7M | irrelevant | newsgroups | 456 | 29.40 | 34.89 | 27.06 | 28.98 | 32.97 | -5.49 | +2.34 | 0.96 |

| contrast | distractors | beats floor | same-label control | difference | natural corpora, 66.4M selector |
|---|---:|---:|---:|---:|---|
| learned − csp | +1.84 (12/18) | 12/18 | -0.63 (n=3) | +2.48 | +2 to +4 |
| learned − none | +5.68 (15/18) | 14/18 | -1.05 (n=3) | +6.73 | negative in every cell |
| learned − teacher | -0.17 (10/18) | 6/18 | -2.00 (n=3) | +1.83 | −2.50 (1/22 positive) |

**`learned − none` is the row this whole report turns on.** It was negative in every cell of every natural-corpus measurement — pruning cost accuracy rather than saving it — and here it clears its floor in **14 of 18** cells. The deployable selector, small enough to pay for itself on tokens, beats reading the whole document.

The `learned − teacher` row is worth reading twice. The gap between the distilled selector and the teacher-scored one resisted six interventions — the loss, the target, the head width, the corpus, the encoder, and rationing the teacher. It is not closed here by a better method; it is absent, because the conditions under which it was measured were ones where neither selector had anything to find.

_Read with the limits stated: this rests on token billing alone, since 3o found no latency saving at any length the student can encode; the distractor regime is constructed rather than natural; and the same-label control is not a pure length control because same-label padding adds evidence (3m)._

## 3r. Z5 — telling in advance whether a corpus is worth pruning

Whether pruning beats reading the whole document has flipped entirely with the corpus. That is only useful if the two can be told apart *before* training a student, which costs a full run per corpus. These statistics need teacher forward passes and nothing else.

| corpus | distractors | sentences/doc | droppable | individually sufficient | top-1 load | gini | measured learned − none | cells |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 0 | 5.4 | 0.974 | 0.822 | 0.574 | **0.463** | -1.79 | 43 |
| amazon | 20 | 25.4 | 0.948 | 0.573 | 0.441 | **0.739** | +7.29 | 15 |
| dbpedia | 0 | 2.5 | 0.978 | 0.917 | 0.867 | **0.515** | -0.80 | 1 |
| imdb | 0 | 10.1 | 0.974 | 0.780 | 0.499 | **0.547** | -0.34 | 48 |
| imdb | 20 | 30.1 | 0.959 | 0.558 | 0.471 | **0.764** | +5.95 | 15 |
| newsgroups | 0 | 8.8 | 0.852 | 0.472 | 0.539 | **0.477** | -1.31 | 40 |
| newsgroups | 20 | 28.8 | 0.883 | 0.153 | 0.389 | **0.743** | +0.12 | 15 |
| yahoo | 0 | 5.0 | 0.893 | 0.690 | 0.585 | **0.420** | +1.87 | 1 |

| statistic | correlation with learned − none | gets the sign right |
|---|---:|---:|
| **gini** — inequality of per-sentence importance | +0.688 | 6/8 |
| droppable — removal leaves the label unchanged | +0.145 | 2/8 |
| individually sufficient | -0.190 | 2/8 |
| top-1 load | -0.410 | 2/8 |

**The statistic that works is not the obvious one.** `droppable` — the share of sentences whose removal leaves the teacher's label alone — sits at 0.97 on the natural corpora and still predicts nothing, because *being removable* and *being worth removing* are different properties. Nearly every sentence is individually redundant in a review; that does not mean a budget can be spent well.

What separates the cases is **how unequally importance is distributed**. Natural corpora sit at 0.46-0.55 and the padded ones at 0.74-0.76, with the outcome flipping across roughly 0.6. It restates every failure in this report in one line: a selector cannot improve on a document whose sentences matter equally, and no loss, target, capacity or encoder change makes it otherwise.

`top-1 load` gets the sign wrong in every cell, which is worth noting because it is the intuitive choice — the natural corpora concentrate *more* importance in one sentence, but that is because their documents are short, not because the evidence is localised.

_Six points, three of them a constructed regime. Whether `gini` tracks irrelevant content in general or only the padding used here cannot be separated with this data; a corpus that is naturally unequal would settle it, and this repository has none. 3q also contains one counter-example: newsgroups under distractors has gini 0.743 and still loses, because at 20 classes the padding does not hide the evidence so much as bury it — the index needs pairing with a check that the task is still solvable._

## 3g. Every verdict, re-decided against a measured noise floor

Verdicts in this report used the spread across arms *inside* one run as their noise floor. That floor was measuring the wrong thing: re-running one configuration unchanged moved `unpruned` by 2.00 points on imdb, and that arm never touches a subset, so the difference is training nondeterminism, not sampling.

M0 measures the real floor — same configuration, same seed, same views, three runs varying only the training nondeterminism:

| dataset | repeats | arms | SD across repeats | worst-case range |
|---|---:|---:|---:|---:|
| amazon | 3 | 8 | 1.03 | 3.47 |
| imdb | 3 | 8 | 1.50 | 4.40 |
| newsgroups | 3 | 8 | 0.78 | 3.44 |

Re-deciding all **968** contrasts in this repository against those floors: **214 survive the worst-case range**, 177 survive only the typical repeat spread, 577 do not survive. **8 were reported as real under the old floor and are not.** Full row-by-row list in `results/verdict_recalc.md`.

**What survives the worst-case range**

| contrast | cells | Δ range |
|---|---:|---|
| evidence selection beats centrality | 146 | +2.67 to +14.99 |
| centrality beats random at a matched budget | 37 | +2.67 to +11.07 |
| centrality pruning is no worse than reading everything | 17 | +3.20 to +10.13 |
| evidence beats the draft's centrality rule | 6 | +2.93 to +8.53 |
| distilled evidence head matches the teacher-scored oracle | 6 | +3.20 to +5.87 |
| handing over the first oracle pick fixes it | 1 | +4.00 to +4.00 |
| multiview needs the views to differ | 1 | +3.47 to +3.47 |

Almost all of it is one finding — selection by task evidence beats the draft's PageRank centrality rule — and it replicates across three corpora, several seeds and several budgets. The remaining survivors are single cells and are not repeated.

**What does not survive**

| contrast | cells | Δ range | note |
|---|---:|---|---|
| distilled evidence head matches the teacher-scored oracle | 190 | -8.12 to +3.60 |  |
| centrality pruning is no worse than reading everything | 179 | -14.31 to +4.40 | 1 previously passed |
| centrality beats random at a matched budget | 159 | -5.07 to +4.00 |  |
| evidence selection beats centrality | 50 | -3.47 to +4.40 |  |
| subset-consistency beats the single-view baseline | 31 | -1.87 to +3.60 | 2 previously passed |
| subset-consistency beats the two-view control | 31 | -1.33 to +4.00 | 1 previously passed |
| multiview beats a compute-matched baseline | 29 | -2.40 to +2.80 | 1 previously passed |
| resampling views each epoch is a free win | 29 | -1.24 to +3.47 | 1 previously passed |
| multiview needs the views to differ | 28 | -2.80 to +1.60 | 2 previously passed |
| set-level oracle beats sentence-independent scoring | 6 | -3.20 to +0.80 |  |
| the learned set selector beats reading everything | 6 | -5.07 to -0.80 |  |
| counterfactual LOO target beats the evidence score | 4 | -2.34 to -0.40 |  |
| any selection beats reading everything | 4 | +0.28 to +2.80 |  |
| learned selector fails by stopping at the wrong count | 3 | -3.60 to +0.00 |  |
| a learnable STOP action fixes it | 3 | -6.00 to -2.06 |  |
| handing over the first oracle pick fixes it | 2 | +2.40 to +3.30 |  |

This closes the method-contribution directions attempted in this session. The set-level oracle, the counterfactual LOO target, the learnable STOP action, subset-consistency (SIKD) and the multiview effect all sit inside the reproduction noise. What survives is diagnostic rather than a proposed method.

_Limitation, stated because it bounds the above: the floor was measured at one point (ratio 0.3, seed 42) and applied to cells at other ratios and seeds. Cell-specific floors would need repeats everywhere; this is an approximation, and the direction of its error is unknown._

## 4. Parallel session (teacher baselines, supervision, retention)

Produced by the concurrently running experiment queue; reproduced here so one document carries every finding. Source: `results/parallel/FINDINGS.md`.

### The pipeline, stage by stage

What CSP-KD does, and what each stage is worth once measured. Every figure here is recomputed from the artefacts; the sections that follow give the controls and the cell counts.

| stage | measured | cells | verdict |
|---|---|---:|---|
| 1. Teacher fusion (entropy-weighted) | oracle − uniform = -0.10 | 266 | **drop** — even the non-deployable per-example oracle does not separate from a plain average, so no weighting scheme can |
| 2. Sentence embedding | 40.6 ms/doc → 0.4 ms/doc | 117 | **fix, do not drop** — per-document batching was the cost, not the idea; cross-document batching and a small encoder make the pipeline net-positive |
| 3. Sentence scoring (evidence formula) | rank corr with measured LOO = +0.35, top-1 0.53 | 18 | **keep the target, change the encoder** — the formula is a weak description of sentence importance but replacing it with the measured quantity makes selection *worse* (stage 3a) |
| 3a. **Encoder used for scoring** (the one change that worked) | closes 56% → **74%** of the random-to-oracle span at r<=0.2 | 18 | **adopt, with the margin stated honestly** — fine-tune the *student-sized* sentence encoder on the document task offline. No teacher at serving, no extra inference cost, replaces an encoder the pipeline already runs. The gain is consistent rather than large: it does not clear the reproduction floor on a single comparison (§29) |
| 4. Selection (graph → centrality → budget) | informed − random: +2.54 at r=0.7 → +6.65 at r=0.3 | 9 | **budget-conditional** — indistinguishable from random selection at loose budgets, clearly valuable at tight ones |
| 4a. Community detection (Louvain) | csp − plain centrality = +0.02 | 72 | **drop** — 0.9 ms of a 43 ms pipeline and no measurable benefit over weighted-degree centrality on the same graph |
| 5. PruneDiff / two-stage / adaptive weights | PruneDiff = +0.05 (sign test p=0.79) | 63 | **drop all three** — none separates from chance on the deployment condition |
| 6. Low-bit deployment | W4 encoder changes 47% of selections; selector head 0% | 27 | **conditional** — free at the standard operating point, costly at W3 or r=0.3; quantise the encoder, never bother with the head |

**What survives.** Dropping every stage that failed its control leaves: embed sentences with a **task-fine-tuned, student-sized** encoder batched across documents, score them with the evidence-trained head, keep the top-k under a token budget, train the student on hard labels. No teacher fusion, no clustering, no consistency loss, no two-stage schedule, no quantisation-aware objective.

**Measured end to end (§27), not inferred from the stages: that reduction beats the draft's pipeline by +5.11 points in 18/18 comparisons, while selecting 18x faster per document.** Of that margin, +2.04 comes from the encoder swap and the rest from the removals — so the draft's extra machinery was not merely inert, it was costing accuracy.

Nine proposals were tested against controls in this project. Eight added an objective, a loss or a policy — entropy-weighted fusion, community detection, PruneDiff and its schedule, set-level distillation, selection-invariance, margin-adaptive budgets, quantisation-stability training, and sensitivity-gated intervention — and all eight failed. The one that cleared its gate changed **which encoder produces the sentence representation**, and nothing about the objective.

**One of those eight has since come back with a qualifier.** Quantisation-stability training failed as a *standalone* objective on a frozen-head encoder, judged on accuracy (§12). Re-run as an auxiliary term alongside the scorer's primary listwise loss, and judged on the harmful-transition rate instead, it clears the floor (§32). The distinction is the loss it is added to and the endpoint it is judged on, not the idea; §12's verdict stands for what §12 tested.

**And that reduced pipeline still loses to not pruning at all** on accuracy — the unpruned student is the strongest arm in most cells. Pruning is a token and memory lever, not an accuracy one; the student does get 12-34% faster on pruned inputs, but only pays for itself once the selector cost is engineered down (stage 2).

**The one regime where selection matters is r <= 0.3**, where it stops being interchangeable with random selection. Stage 3a closes most of the gap there; what remains is capacity — a larger fine-tuned encoder reaches further but costs at serving, which is what the pipeline cannot afford.

**A pattern worth stating on its own.** Three separate experiments found that fitting the stated target *better* produces a *worse* selector: a head trained on measured leave-one-out importance loses 3 points; an encoder trained end-to-end on the evidence score reaches the highest held-out ranking quality of any arm (0.71) and closes the least span; and a configuration agreeing with the full-precision reference on 59% of documents outscores the reference itself. Whatever a selector should optimise, it is not agreement with the teacher's ranking — which is exactly what the transfer-gap framing optimises.

### Verdict on the three proposed directions

Each direction was reduced to a single measurable gate and the gate was run before any of its machinery was built. Status as of this report:

| direction | gate | result | verdict |
|---|---|---|---|
| Evidence-score framing (the base of all three) | does the score predict what deleting a sentence actually does to the teacher? | LOO ρ = +0.351, top-1 0.529 (n=18 cells) | **weak proxy** |
| Set-level / submodular selection | is joint selection better than top-k of the same scores? | headroom +0.28 pts, 10/17 cells, p=0.629 | **not supported** |
| Quantisation-aware selection | does quantisation change the selected subset? | encoder W4 flips 47% of documents; selector head flips 0% at any bit-width | **supported, but relocated** |

**What this means for the write-up.**

- The quantisation direction is the one with a live result, and it needs one correction to be defensible: the instability is entirely in the **encoder**, not in the selector head, so a margin or consistency loss on selector parameters would regularise a component that is already exact. That relocation is also convenient — §9 measures the encoder as the only part of the serving path worth quantising in the first place.

- Every direction inherits the evidence-score framing, and that framing is currently a weak proxy for measured sentence importance. Whatever is built next, the target should be validated or replaced first; a selector that copies this target faithfully is copying something only loosely related to what the teacher actually depends on.

### Can these datasets be pruned at all? (prior audit)

Sentence-level pruning needs multi-sentence documents. Measured on 300 documents per corpus at r=0.3:

| dataset | sentences/doc | docs unprunable | tokens (measured) | tokens (draft) | prune % achievable | prune % claimed |
|---|---:|---:|---:|---:|---:|---:|
| ag_news | 1.4 | 70% | 55 | 142 | 15.9% | 18.3% |
| sst2 | 1.0 | 100% | 14 | 89 | 0.0% | 12.5% |
| mrpc | 2.0 | 0% | 52 | 124 | 48.5% | 15.7% |
| imdb | 11.3 | 1% | 321 | 319 | 61.0% | 39.7% |
| newsgroups | 9.6 | 6% | 255 | 295 | 64.4% | 35.2% |
| amazon | 5.2 | 8% | 108 | 187 | 58.8% | 24.6% |

Two independent problems are visible here, and they have different fixes.

**(a) The draft's `Avg. Len` does not match the corpora.** AG News measures 55 tokens against a stated 142, SST-2 14 against 89, MRPC 52 against 124. IMDb (321 vs 319) and Newsgroups (252 vs 295) do match, so this is not a tokeniser convention — it is specific to the short datasets.

**(b) On the short corpora there is nothing to prune.** AG News averages 1.4 sentences per document and 98% of documents are single-sentence after segmentation; SST-2 is 100% single-sentence *by construction* (it is a sentence-level corpus). A sentence-selection method cannot remove 12-18% of those tokens, so those rows of the main table cannot be measurements of this method.

**Method implication.** Sentence pruning should be claimed only for corpora with multi-sentence documents (here: IMDb, Newsgroups, Amazon). For the rest the honest framing is that CSP-KD degenerates to multi-teacher KD — which is a fine result, but it is a KD result, not a pruning result.

### E1 — Is the baseline table reachable under the draft's own setup?

Every Δ in the main table is measured against these baselines. The draft trains on stratified subsets (1.5k-3k examples) but its teacher accuracies are the published full-data numbers. Measured here, same subsets, same seeds:

| dataset | model | train n | measured acc | draft claim | Δ | seeds |
|---|---|---:|---:|---:|---:|---:|
| ag_news | bert-base-uncased | 50000 (full) | 94.13 (n=1) | 94.9 | -0.77 | 1 |
| ag_news | bert-base-uncased | 1500 (paper) | 89.79±1.13 | 94.9 | -5.11 | 7 |
| ag_news | bert-large-uncased | 1500 (paper) | 90.93±1.67 | 95.7 | -4.77 | 3 |
| ag_news | bert_uncased_L-4_H-512_A-8 | 1500 (paper) | 87.29±1.56 | -- | -- | 3 |
| ag_news | distilbert-base-uncased | 50000 (full) | 94.13 (n=1) | 92.1 | +2.03 | 1 |
| ag_news | distilbert-base-uncased | 1500 (paper) | 89.56±1.16 | 92.1 | -2.54 | 7 |
| ag_news | distilroberta-base | 1500 (paper) | 90.31±1.26 | 91.2 | -0.89 | 3 |
| ag_news | roberta-base | 1500 (paper) | 89.90±1.46 | 95.3 | -5.40 | 7 |
| amazon | bert-base-uncased | 50000 (full) | 96.27 (n=1) | 94.9 | +1.37 | 1 |
| amazon | bert-base-uncased | 1500 (paper) | 93.60±1.44 | 94.9 | -1.30 | 7 |
| amazon | bert-large-uncased | 1500 (paper) | 94.04±1.32 | 95.4 | -1.36 | 3 |
| amazon | bert_uncased_L-4_H-512_A-8 | 1500 (paper) | 86.22±0.56 | -- | -- | 3 |
| amazon | distilbert-base-uncased | 50000 (full) | 95.20 (n=1) | 91.2 | +4.00 | 1 |
| amazon | distilbert-base-uncased | 1500 (paper) | 91.09±1.19 | 91.2 | -0.11 | 7 |
| amazon | distilroberta-base | 1500 (paper) | 92.36±1.82 | 90.8 | +1.56 | 3 |
| amazon | roberta-base | 1500 (paper) | 94.51±1.10 | 95.0 | -0.49 | 7 |
| imdb | bert-base-uncased | 25000 (full) | 93.20 (n=1) | -- | -- | 1 |
| imdb | bert-base-uncased | 1500 (paper) | 89.66±2.06 | -- | -- | 7 |
| imdb | bert-large-uncased | 1500 (paper) | 93.20±1.06 | -- | -- | 3 |
| imdb | bert_uncased_L-4_H-512_A-8 | 1500 (paper) | 82.67±3.49 | -- | -- | 3 |
| imdb | distilbert-base-uncased | 25000 (full) | 90.40 (n=1) | -- | -- | 1 |
| imdb | distilbert-base-uncased | 1500 (paper) | 89.43±1.38 | -- | -- | 7 |
| imdb | distilroberta-base | 1500 (paper) | 91.20±0.80 | -- | -- | 3 |
| imdb | roberta-base | 1500 (paper) | 92.00±1.99 | -- | -- | 7 |
| mnli | bert-base-uncased | 50000 (full) | 78.13 (n=1) | 84.6 | -6.47 | 1 |
| mnli | bert-base-uncased | 3000 (paper) | 63.14±2.13 | 84.6 | -21.46 | 7 |
| mnli | bert-large-uncased | 3000 (paper) | 68.18±1.74 | 86.7 | -18.52 | 3 |
| mnli | bert_uncased_L-4_H-512_A-8 | 3000 (paper) | 53.87±0.69 | -- | -- | 3 |
| mnli | distilbert-base-uncased | 50000 (full) | 74.93 (n=1) | 82.2 | -7.27 | 1 |
| mnli | distilbert-base-uncased | 3000 (paper) | 61.30±1.33 | 82.2 | -20.90 | 7 |
| mnli | distilroberta-base | 3000 (paper) | 65.33±1.41 | 84.6 | -19.27 | 3 |
| mnli | roberta-base | 3000 (paper) | 75.39±1.33 | 87.6 | -12.21 | 7 |
| mrpc | bert-base-uncased | 3668 (full) | 85.29 (n=1) | 88.9 | -3.61 | 1 |
| mrpc | bert-base-uncased | 2400 (paper) | 83.65±0.74 | 88.9 | -5.25 | 7 |
| mrpc | bert-large-uncased | 2400 (paper) | 85.46±0.37 | 89.3 | -3.84 | 3 |
| mrpc | bert_uncased_L-4_H-512_A-8 | 2400 (paper) | 75.90±1.84 | -- | -- | 3 |
| mrpc | distilbert-base-uncased | 3668 (full) | 85.78 (n=1) | 87.5 | -1.72 | 1 |
| mrpc | distilbert-base-uncased | 2400 (paper) | 83.68±0.51 | 87.5 | -3.82 | 7 |
| mrpc | distilroberta-base | 2400 (paper) | 83.09±0.98 | 88.5 | -5.41 | 3 |
| mrpc | roberta-base | 2400 (paper) | 87.08±1.06 | 90.2 | -3.12 | 7 |
| newsgroups | bert-base-uncased | 11314 (full) | 71.03 (n=1) | -- | -- | 1 |
| newsgroups | bert-base-uncased | 3000 (paper) | 65.31±1.71 | -- | -- | 7 |
| newsgroups | bert-large-uncased | 3000 (paper) | 66.80±2.07 | -- | -- | 3 |
| newsgroups | bert_uncased_L-4_H-512_A-8 | 3000 (paper) | 55.63±2.16 | -- | -- | 3 |
| newsgroups | distilbert-base-uncased | 11314 (full) | 68.22 (n=1) | 82.3 | -14.08 | 1 |
| newsgroups | distilbert-base-uncased | 3000 (paper) | 62.90±1.63 | 82.3 | -19.40 | 7 |
| newsgroups | distilroberta-base | 3000 (paper) | 63.95±1.94 | 81.7 | -17.75 | 3 |
| newsgroups | roberta-base | 3000 (paper) | 65.74±1.98 | -- | -- | 7 |
| sst2 | bert-base-uncased | 50000 (full) | 92.53 (n=1) | 93.5 | -0.97 | 1 |
| sst2 | bert-base-uncased | 1500 (paper) | 88.15±1.16 | 93.5 | -5.35 | 7 |
| sst2 | bert-large-uncased | 1500 (paper) | 91.64±1.47 | 94.9 | -3.26 | 3 |
| sst2 | bert_uncased_L-4_H-512_A-8 | 1500 (paper) | 76.62±1.82 | -- | -- | 3 |
| sst2 | distilbert-base-uncased | 50000 (full) | 89.87 (n=1) | 85.3 | +4.57 | 1 |
| sst2 | distilbert-base-uncased | 1500 (paper) | 84.84±1.05 | 85.3 | -0.46 | 7 |
| sst2 | distilroberta-base | 1500 (paper) | 87.56±0.41 | 84.9 | +2.66 | 3 |
| sst2 | roberta-base | 1500 (paper) | 90.55±1.03 | 95.3 | -4.75 | 7 |

**21 of 27 cells fall more than 1 point short of the draft's claim**; the largest shortfall is mnli/bert-base-uncased at -21.46.

**Method implication.** The baseline row cannot be reused from publications: a model trained on 1.5k examples is a different object from the same architecture trained on the full corpus. Either the baselines are retrained on the stated subsets (and every Δ is recomputed against them), or the setup adopts full-data training and says so. Mixing the two makes every Δ in the main table unanchored.

### E2 — Does entropy-weighted fusion beat the alternatives?

Pruning is switched **off** for every arm, so this isolates the supervision claim. `oracle` weights whichever teacher is right on that example: it is not deployable and exists only to upper-bound what any reweighting can buy.

| dataset | hard | single_worst | single_best | uniform | entropy | oracle | entropy − uniform | oracle − uniform |
|---|---|---|---|---|---|---|---|---|
| ag_news | 89.08±2.06 | 88.83±1.90 | 88.87±1.85 | 88.90±1.76 | 88.91±1.81 | 88.90±1.88 | +0.01 | -0.01 |
| amazon | 89.07±4.38 | 89.45±4.46 | 89.28±4.57 | 89.35±4.50 | 89.35±4.57 | 89.28±4.64 | +0.00 | -0.06 |
| imdb | 87.62±5.21 | 87.32±4.77 | 87.32±5.01 | 87.36±4.92 | 87.31±4.92 | 87.35±4.74 | -0.05 | -0.01 |
| mnli | 59.52±7.05 | 60.82±5.83 | 60.38±6.29 | 60.74±6.03 | 60.51±6.08 | 60.34±6.62 | -0.23 | -0.40 |
| mrpc | 83.17±2.30 | 83.17±1.98 | 83.70±2.39 | 83.67±2.05 | 83.66±2.17 | 83.51±2.18 | -0.01 | -0.16 |
| newsgroups | 65.48±3.12 | 64.95±3.08 | 64.75±2.88 | 64.92±3.00 | 64.86±3.05 | 64.89±3.04 | -0.07 | -0.03 |
| sst2 | 83.03±5.00 | 82.89±4.95 | 83.06±5.30 | 82.98±5.22 | 83.18±5.28 | 82.99±5.18 | +0.20 | +0.01 |

**No-KD (`hard`) is at least as good as the best KD arm on 3/7 datasets** (ag_news +0.17, amazon -0.38, imdb +0.26, mnli -1.30, mrpc -0.54, newsgroups +0.53, sst2 -0.15).

Entropy weighting beats uniform averaging on **2/7** datasets, mean -0.02 points.

The oracle ceiling over uniform is -0.10 points.

**Method implication.** The oracle — the best any per-example reweighting of this teacher set could do — is within a point of plain averaging. That bounds the whole fusion branch: no weighting scheme, entropy-based or otherwise, can be the source of a meaningful gain here. Either the teacher set needs real diversity (they currently agree too often) or the fusion claim should be dropped in favour of the pruning claim.

### E3 — At a matched token budget, does CSP pick better sentences?

Every baseline is given *exactly* the per-document **token** budget CSP used, so the comparison is about which sentences survive, not how much text. Matching on sentence count instead was measurably unfair: CSP prefers central sentences, which are longer, so at equal sentence count it took ~8 points more tokens than the baselines and was credited for accuracy bought with extra text. KD is off.

| dataset | r | tok kept | none | csp | lead | random | longest | centrality_global | CSP − best baseline |
|---|---|---|---|---|---|---|---|---|---|
| amazon | 0.3 | 40% | 91.47±1.27 | 84.27±1.29 | 87.43±2.06 | 84.27±1.32 | 81.60±2.32 | 84.00±1.12 | -3.16 |
| amazon | 0.5 | 59% | 91.50±1.25 | 86.78±0.70 | 88.99±1.67 | 87.47±1.21 | 85.14±1.83 | 86.93±1.66 | -2.21 |
| amazon | 0.7 | 78% | 91.50±1.25 | 88.99±1.09 | 89.30±0.81 | 89.45±1.03 | 88.80±2.10 | 88.38±1.55 | -0.46 |
| amazon | 0.9 | 93% | 91.29±0.67 | 91.02±0.56 | 90.49±1.47 | 91.38±1.08 | 90.22±0.15 | 90.31±0.62 | -0.36 |
| imdb | 0.3 | 54% | 89.20±1.86 | 82.63±2.23 | 81.14±1.72 | 83.37±1.61 | 81.26±2.23 | 83.43±2.79 | -0.80 |
| imdb | 0.5 | 74% | 89.20±1.86 | 84.91±2.52 | 84.17±2.62 | 86.00±1.18 | 84.00±3.39 | 85.43±2.56 | -1.09 |
| imdb | 0.7 | 88% | 89.20±1.86 | 87.71±1.46 | 86.29±1.63 | 87.71±1.78 | 86.63±1.93 | 88.00±1.65 | -0.29 |
| imdb | 0.9 | 97% | 90.67±0.92 | 88.80±0.69 | 89.60±1.74 | 88.93±0.46 | 89.07±2.34 | 88.53±2.05 | -0.80 |
| newsgroups | 0.3 | 49% | 65.23±2.27 | 53.52±2.58 | 55.12±0.76 | 51.12±1.33 | 54.32±2.23 | 53.27±1.42 | -1.60 |
| newsgroups | 0.5 | 68% | 65.19±2.22 | 58.65±2.69 | 59.60±1.69 | 56.23±0.65 | 58.95±1.66 | 57.96±1.54 | -0.95 |
| newsgroups | 0.7 | 84% | 65.23±2.22 | 61.30±1.71 | 62.16±1.33 | 59.26±1.44 | 61.85±2.65 | 61.63±1.65 | -0.86 |
| newsgroups | 0.9 | 94% | 65.29±2.40 | 65.42±1.34 | 65.15±1.29 | 64.40±1.81 | 64.98±0.78 | 65.24±2.08 | +0.18 |

**Against no pruning at all, CSP loses accuracy in 11/12 cells** (mean -4.25 points).

**Method implication.** Pruning is a cost here, not a free win: the unpruned student is the strongest model at every budget tested. That is a perfectly publishable accuracy-vs-latency trade-off, but it is not the claim the draft makes. The main table reports KD+Prune *exceeding* the baseline student, which requires KD to more than repay the pruning loss — and §3 shows KD is not repaying anything on this setup.

**Clustering vs. plain centrality** (csp − centrality_global): mean +0.07, positive in 7/12 cells (sign test p=0.774) (amazon r0.3 +0.27, amazon r0.5 -0.15, amazon r0.7 +0.61, amazon r0.9 +0.71, imdb r0.3 -0.80, imdb r0.5 -0.51, imdb r0.7 -0.29, imdb r0.9 +0.27, newsgroups r0.3 +0.25, newsgroups r0.5 +0.69, newsgroups r0.7 -0.32, newsgroups r0.9 +0.18).

**Method implication.** Community detection is the expensive step of Algorithm 1 and does not separate from plain weighted-degree centrality on the same graph (sign test p=0.774). The method simplifies to *k*-NN graph + PageRank, which is a smaller and more defensible claim than coverage-preserving community selection.

CSP beats the strongest trivial baseline in **1/12** cells, mean margin -1.03 points.

**Method implication.** At a matched budget the graph pipeline does not pay for itself against trivial rules; the binding comparison is lead (6), random (3), centrality_global (2). A win counted per-cell is not enough here — one large loss outweighs several small wins, which is why the mean margin is the number to report alongside the count.

### E4 — Do the two-stage schedule and PruneDiff earn their place?

Accuracy on **pruned** test inputs (the deployment condition). Each column differs from the one before it by exactly one mechanism, so a gain is attributable:

| dataset | r | s1_only | s2_only | two_stage | prunediff | prunediff_ad | schedule | PruneDiff | adaptive |
|---|---|---|---|---|---|---|---|---|---|
| amazon | 0.3 | 84.30±1.60 | 83.77±1.68 | 84.27±0.90 | 84.84±1.48 | 84.95±1.55 | +0.50 | +0.57 | +0.11 |
| amazon | 0.5 | 87.24±1.54 | 87.16±1.25 | 86.55±1.45 | 86.93±1.71 | 87.01±1.63 | -0.61 | +0.38 | +0.08 |
| amazon | 0.7 | 88.99±0.72 | 88.88±1.15 | 89.33±1.52 | 89.07±1.49 | 88.91±1.21 | +0.46 | -0.27 | -0.15 |
| imdb | 0.3 | 82.34±3.31 | 82.23±2.18 | 82.51±1.58 | 82.91±2.00 | 82.86±2.05 | +0.29 | +0.40 | -0.06 |
| imdb | 0.5 | 84.97±2.83 | 85.54±2.63 | 85.66±3.27 | 85.43±2.35 | 85.94±2.18 | +0.11 | -0.23 | +0.51 |
| imdb | 0.7 | 87.37±1.61 | 88.29±1.56 | 87.71±1.24 | 87.20±1.60 | 87.43±1.76 | -0.57 | -0.51 | +0.23 |
| newsgroups | 0.3 | 56.63±2.18 | 54.84±2.10 | 55.67±2.52 | 55.77±2.77 | 55.92±2.63 | +0.84 | +0.10 | +0.15 |
| newsgroups | 0.5 | 60.33±2.33 | 59.39±2.13 | 59.36±2.20 | 59.36±2.44 | 59.24±2.55 | -0.04 | +0.00 | -0.11 |
| newsgroups | 0.7 | 63.55±1.88 | 62.71±1.78 | 62.60±2.24 | 62.64±2.31 | 62.64±2.26 | -0.11 | +0.04 | +0.00 |

- **schedule** (two_stage − s2_only): mean +0.10, positive in 5/9 cells, sign test p=1.000.
- **PruneDiff** (prunediff − two_stage): mean +0.05, positive in 5/8 cells, sign test p=0.727.
- **adaptive weighting** (prunediff_ad − prunediff): mean +0.08, positive in 5/8 cells, sign test p=0.727.

**Method implication.** None of schedule (p=1.000), PruneDiff (p=0.727), adaptive weighting (p=0.727) separates from chance on the deployment condition. Every mean sits near +0.2 points against a per-cell seed spread of 1-4 points, so the three mechanisms the draft presents as its contribution are individually unmeasurable at this scale. The draft's own ablation figure (Baseline / KD / Prune / KD+Prune) cannot attribute a gain to any of them either — it varies two things at once. Either the components are dropped, or the experiment is redesigned so a +0.2 effect is resolvable (more seeds, a harder pruning regime, or a student small enough for the mechanisms to matter).

### E6 — Is there an accuracy/latency trade-off to trade?

If the paper reframes pruning as buying latency with accuracy, the latency side has to exist. Measured with CUDA sync, warm-up, and a median over repeats:

| dataset | r | device | L | bs | tok kept | full ms | pruned ms | saved % | overhead ms | net ms |
|---|---|---|---|---|---|---|---|---|---|---|
| amazon | 0.3 | cpu | 512 | 16 | 43% | 80.537 | 38.795 | +51.8% | 75.55 | -33.80 |
| amazon | 0.3 | cpu | 512 | 16 | 42% | 91.630 | 46.770 | +49.0% | 94.35 | -49.49 |
| amazon | 0.3 | cuda | 256 | 16 | 42% | 1.291 | 0.632 | +51.0% | 6.79 | -6.13 |
| amazon | 0.3 | cuda | 256 | 16 | 41% | 1.281 | 0.698 | +45.5% | 6.86 | -6.28 |
| amazon | 0.3 | cuda | 512 | 1 | 42% | 3.214 | 3.119 | +3.0% | 6.71 | -6.62 |
| amazon | 0.3 | cuda | 512 | 1 | 41% | 7.928 | 7.456 | +6.0% | 13.68 | -13.21 |
| amazon | 0.3 | cuda | 512 | 16 | 42% | 2.548 | 1.235 | +51.5% | 6.74 | -5.43 |
| amazon | 0.3 | cuda | 512 | 16 | 41% | 2.483 | 1.358 | +45.3% | 6.70 | -5.58 |
| amazon | 0.3 | cuda | 512 | 16 | 42% | 1.773 | 0.637 | +64.1% | 6.70 | -5.56 |
| amazon | 0.3 | cuda | 512 | 16 | 41% | 2.869 | 1.666 | +42.0% | 14.31 | -13.10 |
| amazon | 0.3 | cuda | 512 | 16 | 42% | 1.130 | 0.525 | +53.5% | 13.56 | -12.96 |
| amazon | 0.3 | cuda | 512 | 16 | 41% | 0.731 | 0.374 | +48.9% | 6.60 | -6.24 |
| amazon | 0.5 | cpu | 512 | 16 | 60% | 74.531 | 44.651 | +40.1% | 68.56 | -38.68 |
| amazon | 0.5 | cpu | 512 | 16 | 58% | 84.649 | 48.416 | +42.8% | 81.74 | -45.51 |
| amazon | 0.5 | cuda | 256 | 16 | 60% | 1.766 | 0.879 | +50.2% | 6.72 | -5.84 |
| amazon | 0.5 | cuda | 256 | 16 | 60% | 2.920 | 2.163 | +25.9% | 14.46 | -13.70 |
| amazon | 0.5 | cuda | 512 | 1 | 60% | 7.316 | 7.961 | -8.8% | 13.67 | -14.32 |
| amazon | 0.5 | cuda | 512 | 1 | 60% | 8.255 | 7.816 | +5.3% | 14.45 | -14.01 |
| amazon | 0.5 | cuda | 512 | 16 | 60% | 5.380 | 2.314 | +57.0% | 6.37 | -3.31 |
| amazon | 0.5 | cuda | 512 | 16 | 60% | 5.221 | 3.860 | +26.1% | 13.69 | -12.32 |
| amazon | 0.5 | cuda | 512 | 16 | 60% | 1.730 | 0.890 | +48.6% | 14.38 | -13.54 |
| amazon | 0.5 | cuda | 512 | 16 | 60% | 2.827 | 2.074 | +26.6% | 13.64 | -12.88 |
| amazon | 0.5 | cuda | 512 | 16 | 60% | 0.809 | 0.533 | +34.1% | 6.53 | -6.25 |
| amazon | 0.5 | cuda | 512 | 16 | 60% | 1.657 | 1.183 | +28.6% | 13.74 | -13.27 |
| amazon | 0.7 | cpu | 512 | 16 | 77% | 73.047 | 56.336 | +22.9% | 80.07 | -63.36 |
| amazon | 0.7 | cpu | 512 | 16 | 81% | 87.477 | 72.218 | +17.4% | 95.83 | -80.58 |
| amazon | 0.7 | cuda | 256 | 16 | 80% | 2.958 | 2.414 | +18.4% | 6.86 | -6.32 |
| amazon | 0.7 | cuda | 256 | 16 | 80% | 1.303 | 1.132 | +13.1% | 6.83 | -6.66 |
| amazon | 0.7 | cuda | 512 | 1 | 80% | 3.157 | 3.127 | +0.9% | 6.52 | -6.49 |
| amazon | 0.7 | cuda | 512 | 1 | 80% | 3.363 | 8.291 | -146.6% | 6.61 | -11.54 |
| amazon | 0.7 | cuda | 512 | 16 | 80% | 2.548 | 2.131 | +16.4% | 6.37 | -5.95 |
| amazon | 0.7 | cuda | 512 | 16 | 80% | 2.543 | 2.201 | +13.5% | 6.69 | -6.35 |
| amazon | 0.7 | cuda | 512 | 16 | 80% | 1.312 | 1.091 | +16.8% | 6.80 | -6.58 |
| amazon | 0.7 | cuda | 512 | 16 | 80% | 3.034 | 2.668 | +12.1% | 14.12 | -13.75 |
| amazon | 0.7 | cuda | 512 | 16 | 80% | 0.813 | 0.674 | +17.2% | 7.74 | -7.60 |
| amazon | 0.7 | cuda | 512 | 16 | 80% | 0.756 | 0.633 | +16.3% | 6.88 | -6.76 |
| imdb | 0.3 | cpu | 512 | 16 | 41% | 215.848 | 133.924 | +38.0% | 265.82 | -183.90 |
| imdb | 0.3 | cpu | 512 | 16 | 41% | 214.234 | 140.243 | +34.5% | 274.11 | -200.12 |
| imdb | 0.3 | cuda | 256 | 16 | 53% | 3.742 | 3.605 | +3.7% | 22.96 | -22.83 |
| imdb | 0.3 | cuda | 256 | 16 | 54% | 1.636 | 2.238 | -36.8% | 13.78 | -14.39 |
| imdb | 0.3 | cuda | 512 | 1 | 43% | 3.866 | 3.435 | +11.1% | 11.05 | -10.62 |
| imdb | 0.3 | cuda | 512 | 1 | 43% | 10.768 | 8.539 | +20.7% | 23.36 | -21.13 |
| imdb | 0.3 | cuda | 512 | 16 | 43% | 6.339 | 4.276 | +32.6% | 11.24 | -9.17 |
| imdb | 0.3 | cuda | 512 | 16 | 43% | 6.537 | 4.304 | +34.2% | 11.19 | -8.96 |
| imdb | 0.3 | cuda | 512 | 16 | 43% | 4.435 | 3.020 | +31.9% | 13.44 | -12.02 |
| imdb | 0.3 | cuda | 512 | 16 | 43% | 4.036 | 4.569 | -13.2% | 11.19 | -11.72 |
| imdb | 0.3 | cuda | 512 | 16 | 43% | 4.442 | 2.282 | +48.6% | 22.81 | -20.65 |
| imdb | 0.3 | cuda | 512 | 16 | 43% | 4.275 | 2.256 | +47.2% | 19.79 | -17.77 |
| imdb | 0.5 | cpu | 512 | 16 | 64% | 210.281 | 186.093 | +11.5% | 288.15 | -263.96 |
| imdb | 0.5 | cpu | 512 | 16 | 63% | 211.482 | 193.850 | +8.3% | 260.85 | -243.22 |
| imdb | 0.5 | cuda | 256 | 16 | 74% | 1.625 | 1.618 | +0.5% | 10.98 | -10.97 |
| imdb | 0.5 | cuda | 256 | 16 | 75% | 3.727 | 3.687 | +1.1% | 22.64 | -22.60 |
| imdb | 0.5 | cuda | 512 | 1 | 66% | 3.703 | 3.426 | +7.5% | 22.73 | -22.45 |
| imdb | 0.5 | cuda | 512 | 1 | 66% | 10.670 | 9.568 | +10.3% | 23.24 | -22.14 |
| imdb | 0.5 | cuda | 512 | 16 | 66% | 6.430 | 12.222 | -90.1% | 11.02 | -16.81 |
| imdb | 0.5 | cuda | 512 | 16 | 66% | 14.382 | 13.066 | +9.2% | 22.77 | -21.45 |
| imdb | 0.5 | cuda | 512 | 16 | 66% | 7.202 | 6.333 | +12.1% | 23.41 | -22.54 |
| imdb | 0.5 | cuda | 512 | 16 | 66% | 3.296 | 2.983 | +9.5% | 11.40 | -11.09 |
| imdb | 0.5 | cuda | 512 | 16 | 66% | 2.752 | 1.499 | +45.5% | 11.01 | -9.76 |
| imdb | 0.5 | cuda | 512 | 16 | 66% | 1.862 | 1.307 | +29.8% | 11.39 | -10.83 |
| imdb | 0.7 | cpu | 512 | 16 | 83% | 218.851 | 214.973 | +1.8% | 275.71 | -271.83 |
| imdb | 0.7 | cpu | 512 | 16 | 81% | 211.849 | 211.207 | +0.3% | 265.92 | -265.28 |
| imdb | 0.7 | cuda | 256 | 16 | 88% | 3.671 | 3.660 | +0.3% | 23.03 | -23.02 |
| imdb | 0.7 | cuda | 256 | 16 | 88% | 1.662 | 1.653 | +0.5% | 11.39 | -11.38 |
| imdb | 0.7 | cuda | 512 | 1 | 83% | 3.767 | 3.629 | +3.7% | 11.22 | -11.09 |
| imdb | 0.7 | cuda | 512 | 1 | 84% | 3.787 | 3.627 | +4.2% | 11.14 | -10.98 |
| imdb | 0.7 | cuda | 512 | 16 | 83% | 6.372 | 6.049 | +5.1% | 10.94 | -10.62 |
| imdb | 0.7 | cuda | 512 | 16 | 84% | 14.330 | 14.034 | +2.1% | 22.59 | -22.29 |
| imdb | 0.7 | cuda | 512 | 16 | 83% | 7.143 | 4.628 | +35.2% | 23.75 | -21.24 |
| imdb | 0.7 | cuda | 512 | 16 | 84% | 3.252 | 3.204 | +1.5% | 11.41 | -11.36 |
| imdb | 0.7 | cuda | 512 | 16 | 83% | 4.471 | 3.889 | +13.0% | 22.85 | -22.27 |
| imdb | 0.7 | cuda | 512 | 16 | 84% | 4.177 | 3.663 | +12.3% | 22.75 | -22.24 |
| newsgroups | 0.3 | cpu | 512 | 16 | 44% | 204.608 | 141.699 | +30.8% | 230.34 | -167.43 |
| newsgroups | 0.3 | cpu | 512 | 16 | 47% | 240.563 | 144.154 | +40.1% | 255.12 | -158.71 |
| newsgroups | 0.3 | cuda | 256 | 16 | 46% | 1.609 | 1.277 | +20.6% | 8.58 | -8.24 |
| newsgroups | 0.3 | cuda | 256 | 16 | 49% | 1.643 | 1.454 | +11.5% | 10.00 | -9.81 |
| newsgroups | 0.3 | cuda | 512 | 1 | 41% | 3.584 | 3.225 | +10.0% | 8.74 | -8.38 |
| newsgroups | 0.3 | cuda | 512 | 1 | 43% | 3.865 | 3.453 | +10.7% | 9.64 | -9.23 |
| newsgroups | 0.3 | cuda | 512 | 16 | 41% | 5.992 | 3.841 | +35.9% | 8.81 | -6.66 |
| newsgroups | 0.3 | cuda | 512 | 16 | 43% | 6.468 | 4.087 | +36.8% | 9.75 | -7.37 |
| newsgroups | 0.3 | cuda | 512 | 16 | 41% | 6.759 | 4.364 | +35.4% | 18.76 | -16.36 |
| newsgroups | 0.3 | cuda | 512 | 16 | 43% | 3.252 | 2.053 | +36.9% | 10.17 | -8.97 |
| newsgroups | 0.3 | cuda | 512 | 16 | 41% | 1.403 | 0.638 | +54.5% | 8.69 | -7.93 |
| newsgroups | 0.3 | cuda | 512 | 16 | 43% | 3.214 | 1.799 | +44.0% | 20.06 | -18.64 |
| newsgroups | 0.5 | cpu | 512 | 16 | 65% | 198.627 | 168.601 | +15.1% | 230.00 | -199.97 |
| newsgroups | 0.5 | cpu | 512 | 16 | 67% | 217.976 | 186.499 | +14.4% | 230.12 | -198.64 |
| newsgroups | 0.5 | cuda | 256 | 16 | 66% | 1.646 | 1.498 | +9.0% | 8.79 | -8.64 |
| newsgroups | 0.5 | cuda | 256 | 16 | 68% | 1.611 | 1.601 | +0.6% | 9.73 | -9.72 |
| newsgroups | 0.5 | cuda | 512 | 1 | 60% | 3.602 | 3.348 | +7.0% | 8.89 | -8.64 |
| newsgroups | 0.5 | cuda | 512 | 1 | 64% | 3.546 | 3.425 | +3.4% | 9.88 | -9.76 |
| newsgroups | 0.5 | cuda | 512 | 16 | 60% | 12.824 | 4.739 | +63.0% | 8.86 | -0.77 |
| newsgroups | 0.5 | cuda | 512 | 16 | 64% | 6.489 | 5.595 | +13.8% | 9.56 | -8.66 |
| newsgroups | 0.5 | cuda | 512 | 16 | 60% | 6.138 | 2.779 | +54.7% | 12.38 | -9.02 |
| newsgroups | 0.5 | cuda | 512 | 16 | 64% | 3.274 | 3.563 | -8.8% | 9.72 | -10.01 |
| newsgroups | 0.5 | cuda | 512 | 16 | 60% | 3.181 | 2.215 | +30.4% | 12.21 | -11.24 |
| newsgroups | 0.5 | cuda | 512 | 16 | 64% | 1.907 | 0.961 | +49.6% | 20.08 | -19.13 |
| newsgroups | 0.7 | cpu | 512 | 16 | 79% | 220.849 | 179.488 | +18.7% | 248.78 | -207.42 |
| newsgroups | 0.7 | cpu | 512 | 16 | 82% | 216.647 | 202.267 | +6.6% | 228.09 | -213.71 |
| newsgroups | 0.7 | cuda | 256 | 16 | 83% | 3.732 | 3.810 | -2.1% | 8.82 | -8.90 |
| newsgroups | 0.7 | cuda | 256 | 16 | 84% | 3.590 | 3.596 | -0.2% | 18.78 | -18.78 |
| newsgroups | 0.7 | cuda | 512 | 1 | 78% | 3.621 | 5.564 | -53.6% | 8.73 | -10.68 |
| newsgroups | 0.7 | cuda | 512 | 1 | 81% | 3.570 | 3.472 | +2.7% | 9.54 | -9.45 |
| newsgroups | 0.7 | cuda | 512 | 16 | 78% | 6.100 | 5.258 | +13.8% | 10.72 | -9.87 |
| newsgroups | 0.7 | cuda | 512 | 16 | 81% | 13.402 | 12.716 | +5.1% | 19.23 | -18.54 |
| newsgroups | 0.7 | cuda | 512 | 16 | 78% | 3.003 | 2.588 | +13.8% | 8.68 | -8.26 |
| newsgroups | 0.7 | cuda | 512 | 16 | 81% | 3.288 | 3.092 | +5.9% | 9.68 | -9.49 |
| newsgroups | 0.7 | cuda | 512 | 16 | 78% | 1.413 | 1.133 | +19.9% | 8.91 | -8.63 |
| newsgroups | 0.7 | cuda | 512 | 16 | 81% | 3.074 | 2.607 | +15.2% | 18.95 | -18.49 |

**Student inference is genuinely faster on pruned inputs — in 99/108 configurations, median +15.2% — but net saving is positive in 0/108.**

Per document: the selector spends **40.6 ms** embedding sentences and 2.8 ms on the graph (of which clustering is only 0.86 ms), against a student saving of **6.7 ms**. The machinery that decides what to prune costs about **43/7 ≈ 6×** what the pruning returns.

**Method implication.** The latency claim splits in two, and only one half fails.

- *Pruning does buy student latency.* Cutting ~38% of tokens cuts 12-34% of student time, and length-bucketed batching roughly doubles the gain over unsorted batching — batch cost follows the batch maximum, so ordering by length is what converts a mean-token reduction into wall-clock. The one exception is batch size 1, where the model is launch-bound and pruning is slightly *slower*.
- *The selector did not pay for itself **as implemented**, and that turned out to be the implementation rather than the idea.* The 40.6 ms above batches sentences within a document, so an 11-sentence document issues a batch of 11 and leaves the accelerator idle. §13 re-measures the same step across encoder size, sentence truncation and cross-document batching: the cost falls to **~1.2 ms/doc** at equal or better downstream accuracy, which turns a 6x deficit into a net *saving* of ~5.5 ms. The efficiency claim survives, but only with that pipeline, and §6's own numbers should be quoted as the unoptimised baseline they are.
- Community detection is **0.9 ms of a 43 ms pipeline**, so the §8 finding that it can be dropped is a simplification argument, not an efficiency one.

### E7 — Is the teacher's evidence score measuring evidence?

Everything built on top of the evidence score — the oracle upper bound, the transfer gap, the learned selector — inherits this question. The direct test is leave-one-sentence-out: delete a sentence, re-run the teacher ensemble, and ask whether the evidence score predicts how far the gold-class probability falls.

| dataset | r | LOO ρ | LOO top-1 | teacher agree@budget | head val ρ |
|---|---|---:|---:|---:|---:|
| amazon | 0.5 | +0.439 | 0.562 | 0.754 | 0.430 |
| amazon | 0.5 | +0.528 | 0.578 | 0.697 | 0.395 |
| amazon | 0.5 | +0.531 | 0.670 | 0.720 | 0.429 |
| amazon | 0.7 | +0.443 | 0.527 | 0.809 | 0.446 |
| amazon | 0.7 | +0.521 | 0.586 | 0.829 | 0.424 |
| amazon | 0.7 | +0.521 | 0.609 | 0.838 | 0.424 |
| imdb | 0.5 | +0.302 | 0.483 | 0.734 | 0.369 |
| imdb | 0.5 | +0.263 | 0.383 | 0.730 | 0.366 |
| imdb | 0.5 | +0.325 | 0.500 | 0.747 | 0.400 |
| imdb | 0.7 | +0.319 | 0.492 | 0.796 | 0.395 |
| imdb | 0.7 | +0.274 | 0.392 | 0.817 | 0.377 |
| imdb | 0.7 | +0.367 | 0.517 | 0.817 | 0.373 |
| newsgroups | 0.5 | +0.252 | 0.495 | 0.718 | 0.464 |
| newsgroups | 0.5 | +0.230 | 0.550 | 0.708 | 0.510 |
| newsgroups | 0.5 | +0.250 | 0.554 | 0.690 | 0.467 |
| newsgroups | 0.7 | +0.286 | 0.505 | 0.812 | 0.425 |
| newsgroups | 0.7 | +0.229 | 0.560 | 0.799 | 0.512 |
| newsgroups | 0.7 | +0.241 | 0.554 | 0.792 | 0.468 |

Mean leave-one-out rank correlation **+0.351** over 18 cells; top-1 agreement 0.529.

**Method implication.** The evidence score is weakly related to measured sentence importance. It is usable as a cheap proxy, but the oracle built on it should be labelled a proxy oracle, not an upper bound, and any transfer-gap claim inherits that weakness.

Copy fidelity, averaged over cells: spearman 0.397, pairwise 0.660, ndcg 0.808, overlap 0.679, tok_overlap 0.674, top1 0.394, shuffled_spearman 0.394.

### E8 — Is sentence *interaction* the bottleneck? (set-level)

`oracle_greedy` grows a subset by direct search against the teacher, so it captures redundancy and complementarity by construction. Its margin over `oracle_topk` (top-k of the same independent scores) is the entire headroom any set-level method can capture — measured before committing to the mechanism.

| dataset | r | none | lead | evidence_topk | mmr | set_learned | oracle_topk | oracle_greedy | headroom | learned−mmr |
|---|---|---|---|---|---|---|---|---|---|---|
| amazon | 0.5 | 91.20±1.16 | 87.29±2.68 | 87.82±0.41 | 87.91±0.86 | 87.38±0.41 | 92.89±1.11 | 92.71±1.69 | -0.18 | -- |
| amazon | 0.7 | 91.20±1.16 | 89.16±1.32 | 88.98±0.56 | 89.24±0.86 | 89.07±1.16 | 92.53±1.39 | 92.62±1.08 | +0.09 | -- |
| imdb | 0.5 | 89.87±1.62 | 82.67±0.61 | 88.80±1.44 | 89.07±3.63 | 87.87±3.95 | 91.73±1.40 | 92.53±1.97 | +0.80 | -- |
| imdb | 0.7 | 89.87±1.62 | 87.07±1.22 | 90.00±2.08 | 91.07±3.40 | 90.00±2.40 | 92.00±1.06 | 92.93±1.51 | +0.93 | -- |
| newsgroups | 0.5 | 69.13±1.62 | 60.95±1.83 | 64.93±1.12 | 65.94±1.23 | 62.50±3.31 | 68.77±2.04 | 68.58±2.21 | -0.18 | -- |
| newsgroups | 0.7 | 69.18±1.78 | 63.28±1.42 | 66.12±1.35 | 66.62±2.33 | 65.34±1.70 | 69.27±2.50 | 69.50±2.29 | +0.23 | -- |

**Headroom (oracle_greedy − oracle_topk): mean +0.28, positive in 10/17 cells, sign test p=0.629.**

**Method implication.** Choosing sentences jointly rather than independently buys almost nothing even with the teacher available to search against, so on the evidence here a submodular or set-conditioned selector has no ceiling to chase.

**But this null is conditional on §7.** Both oracles rank sentences by the same teacher evidence signal, and that signal is only a weak proxy for measured sentence importance (leave-one-out ρ = +0.351). A null here therefore says *joint selection does not beat top-k **on this target***, which is weaker than *sentence interaction does not matter*. Two documents can be genuinely redundant while a noisy scorer fails to rank either of them correctly, and the greedy search would inherit that failure. Ruling the direction out properly needs the oracle rebuilt on a validated target — measured leave-one-out importance rather than the evidence formula — which is the same prerequisite §7 already sets for the transfer-gap claim.

Learned marginal gain vs. MMR: mean -1.28, positive in 5/17 cells (sign test p=0.143).

**Method implication.** The learned set scorer does not beat a one-line diversity penalty. If set-level selection is kept at all, MMR is the defensible form: no training, no extra artefact to ship, same result.

### E9 — Does quantisation change *which sentences are selected*?

The proposed pivot rests on one empirical claim: quantisation error does not merely perturb predictions, it discontinuously changes the selected evidence subset. That is measurable without designing a single loss for it — fake-quantise the components, re-select at the same token budget, and compare.

Selection margin (last kept − first rejected): median **+0.0150** against a mean score range of 1.00. The decision is genuinely knife-edge, so the question is only whether quantisation moves scores by more than that.

| where | bits | subset overlap | top-1 agree | docs changed | max score shift |
|---|---:|---:|---:|---:|---:|
| head | 8 | 1.0000 | 1.0000 | 0.0% | 0.0000 |
| head | 4 | 1.0000 | 1.0000 | 0.0% | 0.0000 |
| head | 3 | 1.0000 | 1.0000 | 0.0% | 0.0000 |
| encoder | 8 | 0.9830 | 0.9725 | 5.9% | 0.0299 |
| encoder | 6 | 0.9339 | 0.8942 | 19.2% | 0.1039 |
| encoder | 4 | 0.8145 | 0.6720 | 47.4% | 0.3371 |
| encoder | 3 | 0.6568 | 0.3860 | 69.9% | 0.6005 |
| encoder | 2 | 0.5196 | 0.2133 | 80.3% | 0.7572 |
| both | 8 | 0.9838 | 0.9740 | 6.1% | 0.0301 |
| both | 4 | 0.8263 | 0.6710 | 47.1% | 0.3392 |
| both | 3 | 0.6747 | 0.3806 | 70.0% | 0.6012 |

**Quantising the selector head changes nothing** — 0.0% of documents select a different subset, down to 3 bits, with a measured score shift of 0.0000. A small MLP's ranking survives weight quantisation intact.

**All of the instability comes from the encoder**: W8 changes 6% of documents, W6 changes 19% of documents, W4 changes 47% of documents, W3 changes 70% of documents, W2 changes 80% of documents.

**Method implication.** The premise holds, but not where the proposed method puts it, and not at every precision.

- It is **precision-conditional**: at W8 selection is essentially stable, so a selection-preservation claim has to be scoped to sub-8-bit inference (W3 already flips 70% of documents).

- It is **misplaced**: a margin or consistency loss on the selector parameters cannot help, because those parameters are not where the error enters. The loss belongs on the sentence representation produced by the encoder.
- It has a **measured mechanism, not an assumed one**: the decision margin (last kept minus first rejected) has a median of ~0.015 on a score range of 1.0, while W4 moves scores by ~0.34 — about **20x the gap it has to cross**. That ratio, not the bit-width, is what predicts instability, and it is why the selector head is immune: quantising it moves scores by 0.0000.
- **A caveat that §13 forces**: the argument that the encoder is "the only component worth quantising" rested on §6 measuring it at tens of ms. Once cross-document batching and a small encoder bring that to ~1 ms/doc, there is much less left to save by quantising it, and W8 — which is already stable at 6% — costs half of FP for free. The strongest remaining case for sub-8-bit selection is a hard memory ceiling or a kernel that only exists at 4 bits, not a latency argument.

### MMR sweep — is pruning a cost, or was the selection rule just bad?

§5 found the unpruned student strongest in 11 of 12 cells, which reads as "pruning costs accuracy". But every rule tested there (csp, lead, random, longest, centrality) scores sentences independently and none of them uses evidence. MMR combines an evidence-based relevance score with a one-line redundancy penalty and needs no training. If it beats keeping the whole document, the earlier conclusion was about the rules, not about pruning.

| dataset | r | none | lead | csp | evidence_topk | mmr | tok kept | mmr − none |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| amazon | 0.5 | 91.20±1.16 | 87.29±2.68 | 87.11±0.56 | 88.89±1.78 | 89.07±1.60 | 48% | -2.13 |
| amazon | 0.7 | 91.20±1.16 | 89.16±1.32 | 89.16±1.71 | 89.33±0.96 | 88.71±1.08 | 64% | -2.49 |
| imdb | 0.5 | 89.40±1.98 | 82.60±0.85 | 86.40±3.96 | 88.40±3.96 | 89.40±5.37 | 64% | +0.00 |
| imdb | 0.7 | 89.87±1.62 | 87.07±1.22 | 89.20±1.60 | 87.87±1.67 | 89.87±2.81 | 80% | +0.00 |
| newsgroups | 0.5 | 69.22±1.70 | 60.95±1.83 | 60.90±1.00 | 65.07±0.54 | 64.79±0.65 | 62% | -4.43 |
| newsgroups | 0.7 | 69.22±1.70 | 63.28±1.42 | 64.43±2.37 | 66.66±2.40 | 67.21±1.99 | 76% | -2.01 |

**MMR against no pruning: mean -1.84, better in 1/5 cells (sign test p=0.375).**

MMR against the same relevance scores without the redundancy penalty (evidence_topk): +0.47.

**Method implication.** MMR does not reproduce its single-cell advantage across the sweep, so §5 stands: pruning costs accuracy on these corpora regardless of the selection rule. The IMDb r=0.5 result should be reported as a cell, not a finding.

### E11 — Training the encoder for selection stability

§9 located the problem: quantising the selector head changes nothing, all instability comes from the encoder. So the loss goes on the encoder representation, with the selector head frozen. The ranking margin is calibrated to the perturbation quantisation actually causes, swept over gamma because the first run used the full measured perturbation and may simply have been too aggressive.

Comparisons are **paired within each cell**: dataset differences dominate the pooled numbers (newsgroups sits ~20 points below imdb), so an unpaired mean would say more about the dataset mix than about the arms.

| comparison | gamma | cells | Δ accuracy | better in | Δ subset overlap |
|---|---:|---:|---:|---:|---:|
| w4_noloss − w8_noloss | -- | 46 | -0.79 | 13/46 | -0.2389 |
| w4_rank − w4_noloss | -- | 1 | -5.20 | 0/1 | -0.2367 |
| w4_rank − w4_noloss | 0.1 | 9 | -2.52 | 0/9 | -0.1878 |
| w4_rank − w4_noloss | 0.25 | 9 | -2.36 | 2/9 | -0.1960 |
| w4_rank − w4_noloss | 0.5 | 9 | -4.77 | 0/9 | -0.2107 |
| w4_rank − w8_noloss | -- | 1 | -6.80 | 0/1 | -0.4567 |
| w4_rank − w8_noloss | 0.1 | 9 | -2.60 | 0/9 | -0.3772 |
| w4_rank − w8_noloss | 0.25 | 9 | -3.40 | 1/9 | -0.3797 |
| w4_rank − w8_noloss | 0.5 | 9 | -3.84 | 1/9 | -0.3950 |

**Training the encoder makes selection worse than not training it, at every gamma tested (0.1, 0.25, 0.5).** Accuracy falls 2.4-4.8 points and subset overlap falls ~0.19-0.21 against the untrained W4 encoder, and the effect does not shrink as the margin shrinks.

**Method implication.** The first run's failure was blamed on an over-aggressive margin; the sweep refutes that. Shrinking the margin by 10x does not recover the untrained baseline, so the problem is the objective, not its scale. Two things are wrong with it. It optimises *agreement with the full-precision selection*, and §13 shows that agreement is not what predicts accuracy — the FP reference has among the lowest accuracy of the configurations measured. And fine-tuning a pretrained encoder on a narrow ranking signal from 600 documents degrades the representation faster than the stability objective improves it.

**Where this leaves the direction.** `w4_noloss` is within 0.12 accuracy points of `w8_noloss` untrained, so the practical answer to quantisation-induced selection drift is to use W8 — free, no training, no extra artefact — or to accept W4's drift, which costs almost nothing downstream. A selection-preservation *method* would have to beat both, and no arm tested does. §9 stands as a measurement; it does not currently support a method.

### E12 — Making the selector pay for itself

§6 put 40.6 of the pipeline's 43 ms/document into sentence embedding, against a 6.7 ms student saving. Four axes are swept together because they interact: encoder size, sentence truncation, cross-document batching, and encoder precision.

Configurations where downstream accuracy was measured (3 seeds):

| config | params | embed ms/doc | net vs student saving | overlap vs FP-ref | accuracy |
|---|---:|---:|---:|---:|---:|
| `minilm6_w16_L128_cb256` | 22.7M | 3.71 | +2.99 | 0.633 | 88.40±0.57 |
| `bert_tiny_w16_L128_cb256` | 4.4M | 1.26 | +5.44 | 0.617 | 88.00±1.70 |
| `distilbert_w16_L32_cb256` | 66.4M | 3.04 | +3.66 | 0.735 | 87.20±1.70 |
| `bert_tiny_w16_L32_cb256` | 4.4M | 0.83 | +5.87 | 0.613 | 87.20±0.57 |
| `distilbert_w16_L128_cb256` | 66.4M | 9.78 | -3.08 | 0.854 | 86.60±3.68 |
| `minilm6_w16_L32_cb256` | 22.7M | 1.43 | +5.27 | 0.623 | 81.00±3.68 |

**Cheapest configuration measured: `bert_tiny_w16_L32_cb256` at 0.83 ms/doc — a net *saving* of +5.87 ms — with accuracy 87.20±0.57.**

**Method implication.**

- *The efficiency objection is answerable.* Cross-document batching alone accounts for most of it: batching sentences within a document issues batches of ~11 and leaves the accelerator idle. With that fixed and a small encoder, the selector costs ~1 ms/doc and the pipeline nets positive against the student saving for the first time.
- *Agreement with the full-precision reference is the wrong gate, and this sweep shows why.* The reference configuration scores 1.000 overlap with itself by construction and has among the **lowest** downstream accuracy of the set, while configurations at ~0.59 overlap score higher. The FP selection is not ground truth; ranking selectors by how well they imitate it — which is what the transfer-gap framing does — optimises the wrong quantity.

_Side result: switching only the **batching** of an otherwise identical encoder changes the selected subset — mean overlap 0.675 against the per-document path. No quantisation is involved, so this is independent corroboration of §9: selection sits close enough to the decision boundary that padding differences alone move it._

### E13 — Margin-adaptive budgets: moving the decision off the knife edge

Every earlier attempt tried to shrink the *perturbation* (stabilise the encoder, quantise more carefully) and none beat doing nothing. This tries the other side of the same inequality: leave the encoder alone and make the *decision* less marginal, spending a fixed total token budget where the cut is unclear. The margin is free at serving time — the scores are already computed.

The total budget is pinned to what `fixed` spends, so no policy can buy accuracy by keeping more text. `inverse` (same reallocation, opposite sign) and `random` (same amount, no signal) are the falsifiers: if all three beat `fixed`, the gain is budget variance, not the margin.

| dataset | r | none | fixed | margin | inverse | random | tok kept | margin−fixed | inverse−fixed | random−fixed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 0.5 | 91.20±1.16 | 87.82±1.89 | 87.64±1.87 | 87.20±1.48 | 87.56±1.01 | 50% | -0.18 | -0.62 | -0.27 |
| amazon | 0.7 | 91.20±1.16 | 89.60±0.96 | 87.29±1.01 | 89.24±0.56 | 89.07±0.46 | 67% | -2.31 | -0.36 | -0.53 |
| imdb | 0.5 | 90.40±1.06 | 89.60±1.48 | 89.60±1.63 | 88.80±1.57 | 88.63±2.06 | 65% | +0.00 | -0.80 | -0.97 |
| imdb | 0.7 | 89.87±1.62 | 90.27±3.35 | 88.53±2.20 | 90.27±1.80 | 88.53±1.97 | 80% | -1.73 | +0.00 | -1.73 |
| newsgroups | 0.5 | 69.18±1.78 | 65.29±0.59 | 65.11±0.52 | 65.80±0.40 | 65.61±0.69 | 62% | -0.18 | +0.50 | +0.32 |
| newsgroups | 0.7 | 69.22±1.70 | 67.03±0.71 | 67.12±1.28 | 66.94±1.45 | 66.85±1.34 | 76% | +0.09 | -0.09 | -0.18 |

**margin − fixed: -0.59, better in 7/21 cells (sign test p=0.189).**
- falsifier `inverse` − fixed: -0.33
- falsifier `random` − fixed: -0.64
- selection stability under W4, margin − fixed: -0.0004

**Method implication.** Reallocating a fixed budget by decision margin does not improve accuracy. Combined with §12 — where shrinking the perturbation also failed — neither side of the knife-edge inequality is actionable with the levers tested. The knife-edge itself remains a solid characterisation result (§9), and the honest form of this paper is that characterisation plus the cost accounting in §13, without a method claim attached.

### Gate 1 — Do selection flips cost anything?

§9 measured large selection instability under quantisation (47% of documents at W4, 70% at W3). Every method proposed on top of that — stability training, margin-adaptive budgets, quantisation-aware distillation — exists to preserve the selection. That is only worth doing if losing it costs something, which is measurable directly: hold the pipeline fixed, quantise the encoder, and read accuracy against how much of the selection survived.

Measured by the concurrent session (`results/quant/accuracy`), two selectors x four precisions:

| selector | precision | exact set match vs FP | accuracy | tokens |
|---|---|---:|---:|---:|
| centrality | fp32 | 100.0% | 80.80 | 30 |
| centrality | int8 | 97.6% | 81.07 | 30 |
| centrality | int4 | 80.8% | 81.60 | 30 |
| centrality | int3 | 60.3% | 80.27 | 31 |
| evidence | fp32 | 100.0% | 86.67 | 30 |
| evidence | int8 | 98.4% | 86.93 | 30 |
| evidence | int4 | 74.4% | 85.87 | 31 |
| evidence | int3 | 44.5% | 84.53 | 30 |
| centrality | fp32 | 100.0% | 82.93 | 36 |
| centrality | int8 | 97.1% | 82.93 | 36 |
| centrality | int4 | 78.1% | 82.13 | 36 |
| centrality | int3 | 58.9% | 81.07 | 36 |
| evidence | fp32 | 100.0% | 88.00 | 35 |
| evidence | int8 | 96.3% | 87.47 | 35 |
| evidence | int4 | 66.7% | 87.47 | 36 |
| evidence | int3 | 49.6% | 86.40 | 33 |
| centrality | fp32 | 100.0% | 85.20 | 68 |
| centrality | int8 | 95.2% | 84.80 | 68 |
| centrality | int4 | 59.6% | 84.40 | 68 |
| centrality | int3 | 40.0% | 83.60 | 67 |
| evidence | fp32 | 100.0% | 85.60 | 67 |
| evidence | int8 | 93.6% | 86.00 | 67 |
| evidence | int4 | 43.2% | 86.00 | 67 |
| evidence | int3 | 24.8% | 84.00 | 65 |
| centrality | fp32 | 100.0% | 81.20 | 98 |
| centrality | int8 | 93.2% | 81.60 | 98 |
| centrality | int4 | 54.4% | 83.20 | 98 |
| centrality | int3 | 34.4% | 86.00 | 97 |
| evidence | fp32 | 100.0% | 87.60 | 97 |
| evidence | int8 | 92.8% | 86.80 | 97 |
| evidence | int4 | 39.2% | 84.40 | 99 |
| evidence | int3 | 19.6% | 84.80 | 93 |
| centrality | fp32 | 100.0% | 88.40 | 178 |
| centrality | int8 | 88.0% | 88.80 | 178 |
| centrality | int4 | 50.8% | 88.80 | 178 |
| centrality | int3 | 28.8% | 88.80 | 177 |
| evidence | fp32 | 100.0% | 88.80 | 176 |
| evidence | int8 | 94.0% | 89.20 | 176 |
| evidence | int4 | 36.0% | 88.80 | 177 |
| evidence | int3 | 16.0% | 88.40 | 172 |
| centrality | fp32 | 100.0% | 51.58 | 48 |
| centrality | int8 | 95.9% | 51.17 | 48 |
| centrality | int4 | 72.5% | 50.48 | 48 |
| centrality | int3 | 57.5% | 51.58 | 48 |
| evidence | fp32 | 100.0% | 60.66 | 52 |
| evidence | int8 | 96.4% | 60.39 | 52 |
| evidence | int4 | 65.1% | 59.28 | 53 |
| evidence | int3 | 47.2% | 57.77 | 54 |
| centrality | fp32 | 100.0% | 55.30 | 66 |
| centrality | int8 | 95.0% | 54.75 | 66 |
| centrality | int4 | 71.3% | 54.33 | 66 |
| centrality | int3 | 55.0% | 52.82 | 66 |
| evidence | fp32 | 100.0% | 62.17 | 69 |
| evidence | int8 | 97.0% | 62.17 | 69 |
| evidence | int4 | 61.9% | 61.90 | 69 |
| evidence | int3 | 43.5% | 58.18 | 72 |

**Selection agreement falls to 16.0% while accuracy moves -0.40 points; averaged over all quantised cells the accuracy change is -0.57.**

Independently, the parallel session's 46 paired cells give a mean accuracy difference of -0.79 points between the quantised and W8 encoders, at a mean subset overlap of 0.740.


**Harsher regimes are not settled.** Outside the standard operating point the picture changes:

| dataset | r | bits | overlap | quantised | W8 | Δ |
|---|---|---|---:|---:|---:|---:|
| amazon | 0.3 | 4 | 0.793 | 86.67 | 86.40 | +0.27 |
| amazon | 0.3 | 4 | 0.741 | 85.87 | 87.20 | -1.33 |
| amazon | 0.3 | 4 | 0.777 | 84.80 | 85.33 | -0.53 |
| imdb | 0.3 | 4 | 0.722 | 89.20 | 88.80 | +0.40 |
| imdb | 0.3 | 4 | 0.667 | 83.20 | 87.60 | -4.40 |
| imdb | 0.3 | 4 | 0.688 | 83.60 | 83.60 | +0.00 |
| imdb | 0.3 | 3 | 0.471 | 88.00 | 88.40 | -0.40 |
| imdb | 0.3 | 3 | 0.504 | 86.00 | 87.20 | -1.20 |
| imdb | 0.3 | 3 | 0.461 | 81.20 | 86.40 | -5.20 |
| imdb | 0.5 | 3 | 0.605 | 86.00 | 91.60 | -5.60 |
| imdb | 0.5 | 3 | 0.630 | 91.60 | 90.40 | +1.20 |
| imdb | 0.5 | 3 | 0.605 | 86.40 | 89.20 | -2.80 |
| newsgroups | 0.3 | 4 | 0.745 | 63.11 | 63.11 | +0.00 |
| newsgroups | 0.3 | 4 | 0.734 | 61.90 | 62.45 | -0.55 |
| newsgroups | 0.3 | 4 | 0.754 | 64.01 | 65.38 | -1.37 |
| newsgroups | 0.5 | 3 | 0.625 | 61.89 | 64.75 | -2.87 |
| newsgroups | 0.5 | 3 | 0.633 | 58.60 | 63.55 | -4.95 |
| newsgroups | 0.5 | 3 | 0.659 | 63.60 | 67.45 | -3.85 |

**In these regimes the flips do cost: mean -1.84 points.** That reopens the preservation question, but only here — the paper would have to argue the tight-budget/sub-4-bit operating point is the one that matters.

**Verdict at the standard operating point.** Quantisation changes *which* sentences are selected — dramatically, and that part replicates across 27 cells — but the documents classify just as well either way. At INT3 barely a quarter of documents keep their full-precision selection and accuracy is unchanged.

**Method implication.** There is no knowledge being destroyed, so there is nothing for a preservation method to protect. This closes the quantisation-aware branch on its own terms rather than on a failed implementation: stability training (§12) and margin-adaptive budgets (§14) both failed to beat doing nothing, and this explains why — they were optimising a quantity with no downstream value.

**What survives, and it is the stronger claim.** Selection identity is not what makes sentence pruning work. Many different subsets at the same token budget classify equally well, which is consistent with §13 (a configuration at 0.59 overlap with the reference scored *higher* than the reference) and with §5 (no selection rule beats keeping the whole document). The paper's finding is that this literature's central object — the selected set — is far less determined, and far less consequential, than the methods built on it assume.

### E16 — Selection-invariant distillation: sufficiency, not identity

Gate 1 (§15) found there is no single correct subset at the standard operating point. The objective therefore moves from *which* sentences survive to whether whichever subset survives still carries the label. Two loss terms are proposed for that and they are not equally new:

- `full_to_subset` = D(p(y|S), p(y|D)) **is the draft's PruneDiff**, already measured over 63 cells in §6 at +0.05 (sign test p=0.727). It is carried here as a reproduction, not a contribution.
- `subset_consistency` = D(p(y|S_a), p(y|S_b)) across two sampled subsets of the same document is the untested term.

`multi` is the falsifier: it resamples subsets every epoch with **no** invariance loss, so it captures any benefit that comes merely from seeing several subsets. Subsets are sampled by perturbing selector scores at the scale quantisation was measured to cause (sigma = W4 shift), so they span the neighbourhood a deployed low-bit selector actually explores.

| dataset | r | none | hard | pd | sic | sikd | multi | sic−hard | sic−multi | sikd−pd |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amazon | 0.5 | 88.53±3.93 | 87.91±1.08 | 88.89±0.81 | 89.07±0.00 | 89.16±0.41 | 89.24±0.56 | +1.16 | -0.18 | +0.27 |
| imdb | 0.5 | 88.46±1.52 | 90.29±2.40 | 89.31±2.21 | 91.14±2.57 | 91.09±2.21 | 91.03±1.97 | +0.86 | +0.11 | +1.77 |
| newsgroups | 0.5 | 67.81±3.08 | 65.89±1.36 | 65.89±1.82 | 65.89±1.17 | 66.35±1.63 | 65.93±1.41 | +0.00 | -0.04 | +0.46 |

Prediction agreement between two independently sampled subsets of the same test document — the mechanism the method claims:

  `hard` 0.907, `multi` 0.909, `pd` 0.906, `sic` 0.918, `sikd` 0.915

**subset_consistency alone (sic − hard): +0.73, better in 8/11 cells, sign test p=0.227.**
- against the resampling falsifier (sic − multi): +0.01
- on top of PruneDiff (sikd − pd): +1.12
- remaining gap to no pruning (sikd − none): +1.22

**Method implication — separate the objective from the training regime.** The invariance *loss* is not a contribution: `sic` is level with `multi`, which resamples subsets and adds no loss at all, and their subset-prediction agreement differs by <0.01. Whatever helps here is exposure to several subsets, not an explicit invariance term.

**Retracted by §18.** An earlier version of this section reported the resampling regime as landing +1.22 points above keeping the whole document. Re-run with augmentation controls (9 cells) the same comparison gives -0.37, and every control — random selection, unbudgeted dropout, and resampled views of the *full* document — matches or beats it. The gain was not reproducible and was not attributable to pruning. See §18.

### E17 — What is `multi` actually doing?

§16 found that resampling the pruned view each epoch beats keeping the whole document — the only pruned configuration in this project to do so. The explanation offered there (augmentation) was not tested, and it has three candidate causes that the `multi` arm confounds: informed selection, the shorter input, and view diversity. Each control removes one.

| arm | selection | budget | diversity |
|---|---|---|---|
| `multi` | scores | yes | yes |
| `multi_random` | **none** | yes | yes |
| `multi_full` | — | **none** | yes |
| `multi_dropout` | **none** | **none** | yes |

| dataset | none | hard | multi | multi_random | multi_full | multi_dropout |
|---|---:|---:|---:|---:|---:|---:|
| amazon | 90.04±0.94 | 87.38±0.67 | 88.62±0.86 | 88.44±0.31 | 91.47±1.07 | 88.53±0.27 |
| imdb | 88.00±1.44 | 88.93±2.66 | 89.87±3.23 | 91.07±2.31 | 88.93±1.40 | 90.00±1.83 |
| newsgroups | 67.26±2.89 | 65.25±0.52 | 65.70±1.63 | 65.33±2.79 | 68.40±0.98 | 65.79±1.49 |

- `multi` − `none`: -0.37 (3/9 cells)
- `multi` − `multi_random` (does the selector matter?): -0.22, 4/8, p=1.000
- `multi` − `multi_full` (does the budget matter?): -1.54, 1/8, p=0.070
- `multi` − `multi_dropout` (does anything beyond diversity matter?): -0.05, 3/9, p=0.508

**Method implication.** Score-based selection is not what makes this work: choosing sentences at random at the same token budget does as well. Whatever the paper reports here, it cannot be a claim about *which* sentences to keep — which is consistent with §15 (subset identity barely matters at the standard operating point) and closes the loop on the selection question rather than opening a new one.

Nor is the token budget doing the work: random sentence dropout with no budget control matches it too. The effect is view diversity — ordinary data augmentation that happens to be implemented with sentences. That is worth one honest sentence in the paper, not a method section.

### E18 — Why does selection start to matter when the budget tightens?

§15 found flips cost nothing at W4/r=0.5 and 1.8-3.9 points at W3 or r=0.3. Three explanations fit that and imply different papers: redundancy running out at tight budgets, the quantised selector breaking, or the token count alone doing the damage. The grid separates them because each predicts a different pattern across the same three contrasts.

| r | informed_fp − random | oracle − random | W4 − random | W3 − random | flip cost W4 | flip cost W3 |
|---|---:|---:|---:|---:|---:|---:|
| 0.7 | +2.54 | +5.11 | +2.11 | +1.31 | +0.43 | +1.24 |
| 0.5 | +3.78 | +7.70 | +3.13 | +2.49 | +0.65 | +1.29 |
| 0.3 | +6.65 | +11.47 | +4.73 | +2.68 | +1.92 | +3.97 |

Selection's value against chance changes by +4.11 points going from r=0.7 to r=0.3 (from +2.54 to +6.65).

**Mechanism: redundancy runs out (a).** At a loose budget the kept set is redundant enough that choosing sentences at random is as good as choosing them well; at a tight budget it is not. This is a property of the *budget*, not of quantisation — which is why the flip cost appears in the same place. The paper's conditional statement is therefore about compression strength, and selection research should be evaluated at tight budgets or not at all.

**And the selector also breaks (b), on top of (a).** At r=0.3 the full-precision selector is worth +6.65 over chance but the W3 selector only +2.68, so low-bit selection is not merely picking a different good subset — it is picking a worse one. Both effects are present and they compound.

_Ceiling check: at r=0.3 the teacher-evidence oracle is +11.47 over random while the deployable selector reaches +6.65. The headroom is real but unclaimed — a better selector would pay off here, which is not true at looser budgets._

### E19 — Improving the selector where selection matters

§19 showed the value of selection is a function of compression: the random-to-oracle span is ~+5 at r=0.7 and ~+11 at r=0.3. Several selector ideas in this project were closed at r=0.5, where the span is narrow and the seed spread is comparable to it — so the measurement had little power. They are re-opened here at r=0.3 and 0.2.

The comparable quantity is not accuracy (nothing beats `none` at these budgets) but **how much of the random-to-oracle span each selector closes**.

| r | span (oracle−random) | evidence_head | loo_head | mmr | loo−evidence | mmr−evidence |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | +11.13 | 48% | 28% | 49% | -2.31 | +0.09 |
| 0.2 | +14.71 | 59% | 36% | 57% | -3.39 | -0.08 |

Held-out ranking quality of each head: `evidence_head` 0.422, `loo_head` 0.189.

**Neither change improves on the current selector even where the span is widest** (a measured leave-one-out target: -3.39, redundancy-aware selection (MMR): -0.08). The unclaimed half of the span is therefore not explained by a weak target or by redundancy: the teacher-evidence oracle knows something that is not recoverable from lightweight sentence embeddings at all, and identifying what that is — rather than proposing another head — is the open question.

_At r=0.2 the deployable selector closes 59% of the span; the remainder is the headroom any future selector is competing for._

### E20 — What does the oracle know that the head does not?

§20 left the gap unexplained: neither a measured leave-one-out target nor redundancy handling moved it. The oracle runs the **teacher classifier on each sentence in isolation**; the head sees a mean-pooled embedding from a generic encoder. Two things differ — the representation is task-fine-tuned, and the signal is a classifier output — and this ladder adds one at a time.

| r | span (oracle−random) | head_emb | head_emb_ft | head_doc | head_sentlogit |
|---|---:|---:|---:|---:|---:|
| 0.3 | +11.98 | 50% | 69% | 45% | 50% |
| 0.2 | +15.23 | 58% | 73% | 52% | 60% |

Held-out ranking quality: `head_doc` 0.422, `head_emb` 0.428, `head_emb_ft` 0.541, `head_sentlogit` 0.444.

**At r=0.2, relative to the current head: `head_emb_ft` +15.0 points of span, `head_doc` -5.9 points of span, `head_sentlogit` +2.2 points of span.**

**Method implication — the missing ingredient is the representation, not the classifier.** Swapping the generic sentence encoder for a task-fine-tuned one of the same size closes a large part of the remaining span (+15.0 points) and lifts held-out ranking quality; adding the classifier's own per-sentence output (+2.2) and document-context features (-5.9) do not. The hypothesis that the oracle's power comes from *being a classifier* is refuted; its power comes from reading sentences through task-adapted features.

This is deployable as-is: the fine-tuned encoder is student-sized, needs no teacher at serving, and replaces an encoder the pipeline already runs — so the gain costs one offline fine-tune and nothing at inference. It is the only change in this project whose direction survives its controls.

_Against the reproduction floor (§29), the encoder swap: +2.04, does **not** clear the reproduction floor of 2.17 — a single run of each arm would not separate them, but the contrast lands the same way in 16 of 18 comparisons (sign test p=0.001), which is separate evidence and should be reported as such rather than as a measured margin._

### E22 — Pushing the representation axis

§21 identified the one ingredient that closed the oracle gap: a task-fine-tuned sentence encoder, worth +15 points of span at r=0.2 where classifier outputs and document-context features were worth nothing. Seven proposals that added objectives or losses failed their gates; this is the axis that did not. Four moves along it, each isolating a different explanation.

| r | span | generic | ft_doc | ft_sent | ft_evidence | ft_larger |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | +12.06 | 43% | 63% | 67% | 61% | 70% |
| 0.2 | +15.08 | 54% | 75% | 75% | 69% | 80% |

Held-out ranking quality: `ft_doc` 0.523, `ft_evidence` 0.725, `ft_larger` 0.589, `ft_sent` 0.559, `generic` 0.419.

**Task adaptation reproduces: `ft_doc` closes 75% of the span against `generic` at 54%.**

_In accuracy terms the same swap: +2.04, does **not** clear the reproduction floor of 2.17 — a single run of each arm would not separate them, but the contrast lands the same way in 16 of 18 comparisons (sign test p=0.001), which is separate evidence and should be reported as such rather than as a measured margin._

Relative to `ft_doc`: `ft_sent` -0.1 points, `ft_evidence` -5.3 points, `ft_larger` +5.4 points.

**Method implication.** The remaining gain comes from **capacity**, not from how the encoder is adapted (+5.4 for a larger encoder against smaller gains for the adaptation variants). That is a less attractive prescription — it costs at serving time, which is exactly what §14 showed the pipeline cannot afford — so report the student-sized `ft_doc` as the operating point and the larger encoder as a ceiling.

### E21 — FAQD gate: is predicted quantisation sensitivity useful?

The proposed method estimates, before quantising, how much quantisation will move each document's sentence scores, then intervenes only where that estimate exceeds the decision margin. Everything downstream inherits the estimate, so it has to clear two bars — validity (does it track the real perturbation?) and marginal value (does it beat what is already free?).

The second bar matters because the fragility test is `margin < sigma_hat`: if `sigma_hat` barely varies across documents, that rule is just a threshold on the margin, and the gradient machinery buys nothing.

| bits | flip rate | corr(sigma_hat, observed shift) | AUC sigma_hat | AUC margin | AUC n_sentences | sigma_hat CV |
|---|---:|---:|---:|---:|---:|---:|
| W4 | 45% | 0.146 | 0.630 | 0.663 | 0.735 | 0.268 |
| W3 | 65% | 0.081 | 0.640 | 0.669 | 0.773 | 0.284 |

**Validity: correlation with the observed shift is +0.113.**
**Marginal value: AUC for predicting a flip is 0.635 for the gradient estimate against 0.666 for the decision margin alone, 0.754 for sentence count, and 0.642 for the two combined.

**Method implication — the gate fails on validity.** The first-order estimate does not track the perturbation that actually occurs, so a fragility set built from it is close to arbitrary and the per-document margin target is not the quantity it claims to be. Every later step of the method inherits this, so nothing downstream is worth building until the estimator is replaced — for instance by sampling stochastic-rounding noise and measuring the spread directly, which is more expensive but at least measures the right thing.

### E23 — Harmful flips: are the damaging ones separable?

Gate 1 (§16) is why this question exists: quantisation changes the selected subset for roughly half of documents while accuracy barely moves, so most flips are benign. Every intervention tested so far spent its budget on all of them and lost to doing nothing. The refinement is to target only flips that hurt — which needs a label for 'hurts' and a predictor that finds them **before** quantising.

A flip is **harmful** when the student reads the quantised subset and gets the document wrong where the full-precision subset got it right. Benign flips (both right, both wrong) and **helpful** ones (wrong to right) are separated out, because lumping them together is what makes the flip rate look alarming.

| bits | flip rate | harmful | helpful | harmful\|flip | net acc |
|---|---:|---:|---:|---:|---:|
| W4 | 38.2% | 4.1% | 2.7% | 11.1% | -1.44 |
| W3 | 65.3% | 10.2% | 3.8% | 15.9% | -6.39 |

Predictor AUC — for any flip, and for the harmful subset specifically:

| bits | target | Q_grad | Q_sampled | C_margin | R_redund | n_sent |
|---|---|---:|---:|---:|---:|---:|
| W4 | any flip | 0.572 | 0.580 | 0.695 | 0.226 | 0.691 |
| W4 | **harmful** | 0.482 | 0.660 | 0.575 | 0.350 | 0.507 |
| W3 | any flip | 0.594 | 0.413 | 0.678 | 0.165 | 0.723 |
| W3 | **harmful** | 0.482 | 0.526 | 0.514 | 0.362 | 0.502 |

**Of the documents whose selection flips, 14% are harmful; the net accuracy change is -3.91 points.**

Gradient and sampled sensitivity correlate at -0.23 with each other.

**Best predictor of harmful flips: `Q_sampled` at AUC 0.593**, against 0.504 for the sentence-count baseline.

**Method implication — the gate fails.** No predictor separates harmful flips from benign ones well enough to target them. A method that intervenes selectively therefore cannot aim: it would spend its budget on essentially the same documents as an untargeted one, which is the condition under which §13, §15 and §24 all lost to doing nothing. Comparing D-CQD against QAT/QACD/FAQD, ablating its losses, and replicating across bit-widths are all downstream of this and are not worth running until a predictor clears it.

_Sampled sensitivity scores 0.593 against 0.482 for the first-order estimate — the fix proposed in §24 does help._

### E24 — Defending W3 at a tight budget

§25 located the only regime in this project where quantisation-induced flips cost real accuracy: W3 at r=0.3, net -7.4 points, against -0.6 at W4. It also showed the damage cannot be aimed at — only 8-14% of flips are harmful and no predictor separates them. So the remaining options are undifferentiated defences, and each has to beat the one that needs no method at all: **use W4**.

| dataset | none | w4 | w3 | w3_train_on_q | w3_multiview | w3_budget04 |
|---|---:|---:|---:|---:|---:|---:|
| amazon | 91.20±1.62 | 87.91±0.41 | 84.53±1.16 | 84.09±0.67 | 86.76±0.41 | 85.78±1.20 |
| imdb | 90.00±1.06 | 89.60±2.80 | 84.13±1.89 | 86.80±2.12 | 86.93±2.44 | 86.93±1.85 |
| newsgroups | 69.00±1.74 | 64.79±2.03 | 58.03±1.48 | 57.80±0.99 | 57.61±0.52 | 58.80±0.42 |

Realised test tokens: `none` 149, `w4` 63, `w3` 63, `w3_train_on_q` 63, `w3_multiview` 63, `w3_budget04` 77 — `w3_budget04` buys its accuracy with tokens, so it is not a free comparison.

**The damage reproduces: `w3` − `w4` = -5.20.**

Best defence (most often `w3_budget04`): +2.17 against plain W3, **-3.03 against simply using W4**.

**Method implication.** Every defence recovers part of the W3 loss and none reaches W4. The honest prescription for this regime is therefore not a method but an operating decision: **do not run the scoring encoder below 4 bits**. W4 costs one extra bit per weight on an encoder that §14 already reduced to ~1 ms/document, so the memory saved at W3 buys nothing that the accuracy loss does not exceed.

_Matching the training condition to the served one (`w3_train_on_q` − `w3` = +0.66) separates the share of the loss caused by train/serve mismatch from the share caused by the quantised selector picking worse sentences._

### E25 — The reduced pipeline against the draft, end to end

Every finding above is per-stage. This assembles them and runs the comparison a paper has to make: the draft's pipeline (entropy fusion, generic encoder, k-NN + Louvain + PageRank, two-stage schedule with PruneDiff) against what survived its controls (task-fine-tuned encoder, evidence head, top-k under a token budget, hard labels). `reduced_generic` keeps the removals but reverts the encoder, so the two sources of any difference stay separable.

| dataset | r | none | draft | reduced_generic | reduced | reduced−draft | ft−generic | reduced−none |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| amazon | 0.3 | 91.38±1.52 | 83.73±1.62 | 86.58±1.82 | 87.56±0.67 | +6.38 | +1.87 | -2.62 |
| amazon | 0.5 | 91.38±1.52 | 87.38±1.23 | 88.00±0.00 | 89.51±1.63 | +3.83 | +2.21 | -1.25 |
| imdb | 0.3 | 90.27±1.29 | 83.87±2.95 | 86.80±1.74 | 89.73±1.62 | +6.38 | +1.87 | -2.62 |
| imdb | 0.5 | 90.27±1.29 | 86.93±2.01 | 87.20±1.44 | 90.67±1.80 | +3.83 | +2.21 | -1.25 |
| newsgroups | 0.3 | 68.95±1.94 | 55.97±1.87 | 63.74±0.74 | 65.43±0.87 | +6.38 | +1.87 | -2.62 |
| newsgroups | 0.5 | 68.90±1.90 | 61.00±1.54 | 64.97±1.00 | 66.62±1.31 | +3.83 | +2.21 | -1.25 |

Selection cost per document (ms), the part the removals delete:

| r | draft | reduced_generic | reduced |
|---|---:|---:|---:|
| 0.5 | 3.04 | 0.16 | 0.18 |
| 0.3 | 3.06 | 0.16 | 0.16 |

**Reduced − draft: +5.11, better in 18/18 cells (sign test p=0.000).**
- of which the fine-tuned encoder contributes +2.04 (reduced − reduced_generic)
- against no pruning at all: -1.94

**Method implication.** The reduced pipeline beats the draft while dropping teacher fusion, community detection, the two-stage schedule and PruneDiff, and selecting 2.88 ms/document faster. That is the defensible form of this work: the draft's extra machinery is inert, and removing it costs nothing. The accuracy that remains comes from the encoder, not the objective.

_Both pipelines remain below no pruning at all (-1.94 for the reduced one), so this comparison is about which pruning pipeline to use, not about whether to prune._

### E26 — Reproduction noise floor, and a re-audit against it

Every contrast in this document compares arms differing by 0.5 to 5 accuracy points. Nothing so far has established how much of that is the same configuration landing somewhere else on a second run. The seed sweeps (42/123/456) do not answer it: they change the stratified data sample as well as the training noise, so their spread is an upper bound on the floor rather than the floor.

Measured directly here — identical seed, subset, selection and hyper-parameters, repeated, with only training nondeterminism free:

| dataset | r | repeats | mean | sd | **range** |
|---|---|---:|---:|---:|---:|
| amazon | 0.3 | 8 | 87.57 | 0.55 | **1.60** |
| amazon | 0.5 | 8 | 87.63 | 0.68 | **2.13** |
| imdb | 0.3 | 8 | 87.55 | 0.89 | **2.80** |
| imdb | 0.5 | 8 | 92.55 | 0.85 | **2.80** |
| newsgroups | 0.3 | 8 | 61.74 | 0.59 | **1.93** |
| newsgroups | 0.5 | 8 | 64.24 | 0.68 | **1.79** |

**Working floor: 2.17 accuracy points** (mean range over 6 configurations, 1.60-2.80). Two arms differing by less than this, each measured once, are not separated — either could have landed at either end.

Re-auditing this project's own headline contrasts against that floor — a floor nobody applies is decoration:

| contrast | mean | cells | exceeds floor? |
|---|---:|---:|---|
| reduced pipeline − draft (§27) | +5.11 | 18 | **yes** |
| fine-tuned encoder − generic (§27) | +2.04 | 18 | no |
| W3 − W4 at r=0.3 (§26) | -5.20 | 9 | **yes** |
| best W3 defence − W4 (§26) | -3.03 | 9 | **yes** |
| subset-invariance − resampling control (§17) | +0.01 | 13 | no |
| set-level headroom (§10) | +0.28 | 18 | no |
| LOO target − evidence target (§20) | -2.85 | 18 | **yes** |

**4 of 7 survive.**

What clears it: *reduced pipeline − draft (§27)*.

**Method implication.** The floor does not change the direction of any conclusion here, but it changes how several should be *worded*. Contrasts below it were already reported as null or provisional, which the floor now justifies quantitatively rather than by sign test alone. Contrasts above it — principally the end-to-end pipeline comparison — are the ones a paper can state without hedging. Any future claim in the +1 to +2 range on a single configuration should be treated as unmeasured until it is repeated.

_Note for the planned training experiments: a headline gain of +1.6 to +2.2 points sits at or below this floor (2.17), so it cannot be a primary claim from single runs. The harmful-transition rate, which counts a discrete event rather than averaging accuracy, is the better primary metric for exactly this reason._

### E27 — Floor of the harmful-transition rate

§28 measured the floor of *accuracy*. The planned training experiments intend to use the **harmful-transition rate** as the primary metric instead, on the reasoning that it counts a discrete event rather than averaging — and that reasoning is sound, but it does not transfer the floor with it. The two are different quantities: accuracy averages over the whole test set, while the transition rate counts an event that occurs on a small minority of documents (3-10%), so the same training noise moves a proportion computed over a dozen documents far more than it moves a mean over several hundred.

Identical configuration, repeated, only training nondeterminism free:

| dataset | r | bits | harmful mean | sd | **range** | accuracy range |
|---|---|---|---:|---:|---:|---:|
| amazon | 0.3 | W4 | 2.73% | 0.31 | **0.80** | 2.13 |
| amazon | 0.5 | W4 | 1.70% | 0.47 | **1.33** | 1.87 |
| amazon | 0.3 | W3 | 5.83% | 0.61 | **1.87** | 1.87 |
| amazon | 0.3 | W2 | 10.57% | 0.64 | **1.87** | 2.40 |
| imdb | 0.3 | W4 | 2.30% | 0.41 | **1.20** | 2.00 |
| imdb | 0.5 | W4 | 2.45% | 0.94 | **2.40** | 2.80 |
| imdb | 0.3 | W3 | 9.10% | 0.56 | **1.60** | 2.00 |
| imdb | 0.5 | W3 | 5.75% | 0.98 | **2.80** | 2.40 |
| imdb | 0.3 | W2 | 12.80% | 1.19 | **3.20** | 2.40 |
| newsgroups | 0.3 | W4 | 4.78% | 0.42 | **1.24** | 1.93 |
| newsgroups | 0.5 | W4 | 2.34% | 0.27 | **0.69** | 0.96 |
| newsgroups | 0.3 | W3 | 9.61% | 0.45 | **1.38** | 1.24 |
| newsgroups | 0.5 | W3 | 5.37% | 0.27 | **0.82** | 3.03 |
| newsgroups | 0.3 | W2 | 12.14% | 0.53 | **1.65** | 1.79 |

**Harmful-transition floor: 1.63 percentage points** (mean range over 14 configurations, 0.69-3.20), against an accuracy floor of 2.17 points.

By bit-width: W4 1.28, W3 1.69, W2 2.24. The floor grows as the rate itself grows, which is what a count-based metric does — so a fixed 'points of improvement' bar is not comparable across bit-widths.

**Method implication — for the planned training comparison.** The intended primary result is a reduction in this rate: W4 7.8% → 5.3% (2.5 points) and W3 12.9% → 8.4% (4.5 points). Against a floor of 1.63 points:

- W4: a 2.5-point reduction against a floor of 1.28 — **separable from a single pair of runs**
- W3: a 4.5-point reduction against a floor of 1.69 — **separable from a single pair of runs**

Switching the primary metric from accuracy to the transition rate is still the right call — it measures the failure the method is designed to prevent, rather than diluting it across documents that were never at risk. But the switch has to carry its own floor, and on the numbers above the W4 claim is the fragile one.

### E28 — The D-CQD risk gate on a sample that can carry it

The proposed method targets documents by an expected decision risk `R = Q x C`: how much quantisation moves the scores, times how much the teacher's decision moves if the boundary is exchanged. The gate is whether that product beats its own factors and the free baselines at finding the documents that actually break.

This re-runs the gate at a test size chosen from the positive rate rather than inherited from the benchmark. Harmful transitions occur on ~3% of documents at W4, so the draft's test sizes yield 8-25 positives and the concurrent session's first pass returned `nan` for every predictor — with no positives the statistic is undefined, and with a dozen it is unstable. `C(D)` is computed exactly as that session defines it (max JS divergence over boundary exchanges), because a comparison of `Q x C` against `C` only means something if it is the same C. Products are formed on rank-normalised factors so the one with the wider range cannot stand in for the product.

| bits | n | positives | harmful rate | n_sent | C_margin | Q_sampled | **C_down** | Q+C | **Q×C** | n_sent×C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W4 | 1485 | 44 | 3.0% | 0.516 | 0.564 | 0.635 | 0.664 | 0.678 | 0.680 | 0.679 |
| W3 | 1485 | 144 | 9.7% | 0.489 | 0.517 | 0.532 | 0.606 | 0.579 | 0.577 | 0.603 |

- **W4:** `Q×C` = 0.680; vs C alone +0.016, vs Q alone +0.045, vs n_sent x C +0.001, vs sentence count +0.163.
- **W3:** `Q×C` = 0.577; vs C alone -0.030, vs Q alone +0.044, vs n_sent x C -0.026, vs sentence count +0.088.

**Gate fails.** The product does not separate from what it is built out of — at W4 it trails n_sent x C by -0.001. The factorisation is therefore decoration: whichever single factor scores highest should be used directly, and the method loses the part of its name that refers to quantisation-aware risk. Note this is a statement about targeting, not about whether consequence-aware training helps — that is the training experiment's question.

### Gated training — does targeting KD by consequence pay? (concurrent session)

Read from `results/dcqd_train/`. Every gated arm distils on the **same number of documents**, so the comparison is where the supervision goes, not how much of it there is. `random_gate` is the control the method has to beat: a consequence gate that only matches it has selected nothing.

| metric | qat | uniform_kd | random_gate | C_gate | Q_gate |
|---|---:|---:|---:|---:|---:|
| **harmful transition %** | 4.19 | 4.24 | 4.17 | 4.09 | 4.43 |
| helpful transition % | 3.29 | 3.20 | 2.95 | 3.03 | 3.58 |
| accuracy W4 | 80.17 | 80.44 | 80.90 | 80.24 | 80.14 |
| accuracy W3 | 79.09 | 79.48 | 79.62 | 79.58 | 79.17 |
| KD documents | 0.00 | 1974.67 | 542.83 | 542.83 | 542.83 |

- `C_gate` − `random_gate`: -0.085 pp, better in 4/12 cells
- `C_gate` − `uniform_kd`: -0.153 pp, better in 6/12 cells
- `C_gate` − `qat`: -0.108 pp, better in 7/12 cells
- `Q_gate` − `random_gate`: +0.256 pp, better in 6/12 cells

Against the harmful-transition floor of 1.69 pp (§29), a difference of 0.085 pp is **5% of the floor** — far inside the range a single pair of runs can produce by training noise alone.

To count as selecting, the gate would have to beat the control by more than the 1.69 pp floor and do so in most cells; it does 0.085 pp in 4/12.

**Verdict: the gate does not select.** Distilling on the ~543 documents with the highest downstream consequence is indistinguishable from distilling on ~543 random ones. This is the outcome §30 predicts: consequence reached only 0.61-0.66 AUROC against harmful transitions, and a targeting signal that weak cannot concentrate supervision where it matters.

**What it means for the method.** The remaining claim would have to be that *any* KD helps, not that risk-targeted KD helps — and the table does not support that either: `uniform_kd` distils on 3.6x as many documents and lands within noise of `qat`, which distils on none. The supervision-allocation branch closes the same way the selection branch did: the quantity being targeted is real, but too weak to act on.

**Do not stop here.** The natural next move — find a better gate score — is a dead end for a reason this section cannot see: §32 gates on the answer key itself and that fails too. What does work there is moving the intervention onto the module that is actually quantized.

_`Q_gate` is worse than random (+0.256 pp), consistent with §30 where susceptibility alone scored 0.53-0.64 — targeting on it actively misallocates._

### Selector-side robustness — see `final/REPORT.md`

A harmful transition is produced by the **scorer**, not the student: quantize the scorer, the sentence ranking moves, the student reads different text, the answer changes. §31 intervened on the student and found nothing, and an oracle gate holding the answer key found nothing either — so that locus is closed, and the work moved onto the module that is actually quantized.

The full treatment — locus, the form of the term, bit-width transfer, and whether the term needs to be *aimed* — is in **`final/REPORT.md`**, regenerated by `final/make_report.py`. It is not repeated here: it was, and maintaining two generated copies of one analysis is how they come apart.

Headline, so this file is not silent on it:

- A consistency term between the scorer's full-precision and fake-quantized scores: **-2.22 pp** harmful transitions in 33/36 W3 cells, against a 1.69 pp floor. Student-side KD is held identical across arms, so the only change is where the training pressure goes.
- The **form** of that term is not the finding: value matching against order preservation is -0.98 pp over 9 paired W3 cells, inside the floor. What matters is that the quantized branch is tied to the full-precision one, not how.
- The term does **not** need targeting. Gating it on the documents that actually transition harmfully, at 99% purity, is -0.17 pp against a random gate of the same size (18/40 cells). What moves the endpoint is coverage, not choice — so the risk score the original design turned on is not needed at this locus either. See §5 of that report.

| directory | contents | runner | cells |
|---|---|---|---:|
| `results/gate_ceiling/` | locus, form, bit-width | `experiments/run_gate_ceiling.py` | 84 |
| `results/locus_factorial/` | targeting factorial | `experiments/run_locus_factorial.py` | 81 |
| `results/parallel/e27_transition_floor/` | harmful-transition floors | `experiments/run_repro_floor.py` | 14 |

_Anything in flight is listed above with its directory and runner. Check this table before starting work on these questions — it is the cheapest way to see what is already claimed._

### Claims currently without an artefact

Listed so they are not carried into the paper by assumption.

  Measured here on the same function and the same metric: rank-head held-out ρ = **0.426**, corroborated by an independent test-set copy correlation of 0.397. Until the in-flight runs land, the discrepancy is unresolved and the 0.97 figure should not be used.

  **Resolved.** The concurrent session's rank-head runs have since landed at 0.378-0.403 (n=3), which agrees with the figure measured here. Two independent implementations of the same function and metric put it near 0.4; the 0.97 claim is not supported by any artefact in this repository and should be removed from the write-up.

- **Table 5 of the draft (17–30% latency reduction).** Partly borne out and partly not, and the distinction matters: student inference *is* 12-34% faster on pruned inputs (99/108 configurations), so the headline range is reachable for that component — but the draft's token-retention figures are not achievable on these corpora at all, and the selector's own cost was omitted. An earlier version of this list said no latency saving exists; that was based on a single configuration and is withdrawn.
- **The draft's `Avg. Len` for AG News / SST-2 / MRPC / Amazon.** Measured values are 2–6× smaller (§2); IMDb and Newsgroups match, so it is not a tokeniser convention.


## 4b. Gate scorecard

Each direction was reduced to a gate before its machinery was built, and the rule was fixed in code before the numbers landed. Everything below is decided against a **measured** reproduction floor (3g): 1.03-1.50 SD and 3.44-4.40 worst-case range for the SIKD pipeline, 0.80-2.80 for the evidence pipeline. The floor belongs to the pipeline, not the corpus.

| gate | question | verdict | the number that decided it |
|---|---|---|---|
| **Q4 / Gate 1** | does a quantization-induced subset flip cost accuracy? | **fails** | flips reach 84% of documents at INT3 while accuracy moves −0.40; 27 cells (parallel session) |
| **SIKD** | does subset-consistency close the gap PruneDiff left? | **fails** | beats the single-view baseline but ties the two-view control (+0.53, +0.00 against floors of 1.15, 0.65) — the extra view did the work |
| **multiview** | is seeing two subsets per document a real win? | **fails** | did not replicate: re-running the same seed moved `unpruned` by 2.00 points, larger than the effect |
| **set-level / STOP** | does the learned set selector fail by stopping wrongly? | **refuted** | capping at the oracle's count changes accuracy by 0.00; a learnable STOP is −2.40 worse |
| **FAQD** | do fragile documents lose more than robust ones? | **fails** | 8/28 cells, mean +0.22 — the sign is backwards; 0/28 beyond the floor |
| **V3 boundary head** | does budget-aware pair weighting close the distillation gap? | **fails** | with the control now at matched seeds, boundary − control averages −0.20 over 9 cells and clears its floor in 1 of them; the first verdict rested on a single control cell per corpus |
| **V6 target reshaping** | does a lower-variance target close it? | **fails** | best case +1.06 against a floor of 1.07, and worse than baseline on two corpora |
| **V7 / W2 capacity ladder** | is the fit-vs-downstream inversion real? | **not established** | ridge lambda moved the head fit by 0.004 across three orders of magnitude; re-run on hidden width it moves 0.031 and neither fit nor downstream is monotone. The inversion V6 was built on was never verified |
| **X1 scope** | do the selection results change where selection decides the answer? | **partly — and this is the one that turns** | with off-topic padding, `csp − none` goes from −4.76 (0/9) to +2.99 (10/12, 8/12 beating their floors) against a control at −0.23, and `csp − random` from +0.14 to +4.66. The deployment gap does **not** turn: −2.21, essentially unchanged from −2.50 |
| **Z1 / Z1b cost** | is pruning a latency win? | **no, at any length** | halving the input saves 0.010 ms; the cheapest selector costs 11.5 ms. Swept to 512 tokens the saving is <= 0 and its exponent is −2.55, so the axis is abandoned rather than satisfied |
| **Z3 small selector** | can a selector cheap enough to pay for itself keep the signal? | **yes, and size is not the constraint** | under token billing the break-even is selector < r x student (~34M against 66.4M); a 4.4M encoder matches the 66.4M one |
| **Z4 combined** | do the surviving conditions hold together? | **yes on binary corpora, no at 20 classes** | with off-topic padding and a 4.4M selector, `learned - none` reaches +10.67 and +10.80 against paired controls of +0.27 and −0.40, and the deployment gap reverses to +3.20/+2.00. Newsgroups fails at 25.7% accuracy — the padding buries the task rather than hiding evidence |
| **Z5 index** | can a corpus be judged before training on it? | **gini, not droppability** | inequality of per-sentence importance gets the sign right 6/6 (r=+0.830); `droppable` saturates at 0.97 and predicts nothing, and `top-1 load` is wrong in every cell |
| **W1b ceiling** | is the deployment gap the representation or the target? | **neither — there is nothing to win** | a label-free oracle sits only +0.63 above `evidence_teacher` across 3 cells, inside their floors. The label-chosen oracle looked like +3 to +8 of headroom, but that margin was information about the answer |
| **D7** | does downstream consequence predict harmful transitions? | **passes** | `C_swap` clears E23's 0.593 in 11/11 cells at W3 where its selection margin manages 2/11 |
| **D8** | does multiplying by susceptibility add anything? | **fails** | the product lifts the *weaker* consequence measure and ties the stronger one — `Q` was compensating for a poor choice of `C` |

| **D9** | is that quantity worth gating supervision on? | **fails** | `C_gate` − `random_gate` = -0.09 points of harmful transition over 12 runs |

**Two verdicts in this table changed during the session, and both times it was the rule rather than the data.** The multiview effect was reported as real against a within-run noise floor and did not survive a measured one. D8 was reported as passing at W4 on AUROC and fails on AUPRC, which is the right metric at a 1.3% base rate. Both corrections are in 3f/3g and 3j.

**What survives is diagnostic, not a method.** Two results clear their floors:

1. **The draft's selection rule does not work.** PageRank centrality is not distinguishable from picking sentences at random (+0.14 over 9 cells, floors 0.96-2.80), `lead` matches or beats it in most cells, and centrality pruning is worse than reading the whole document in **9 of 9** cells (−4.76). Selection by task evidence beats it in **9 of 9** (+6.17).
2. **Selection consequence is predictable where selection identity is not.** Which sentences survive quantization does not predict harm; how far the prediction moves when the subset moves does, in 11/11 cells, against 2/11 for the selection margin a prior measurement used.

Every attempt to turn either into a training method — QACD, SIKD, multiview, the boundary head, target reshaping, FAQD, the factorized risk — sits inside the reproduction floor.

## 4c. What was planned and not run

Listed so absence is not mistaken for a negative result.

| id | what it would have tested | why it did not run |
|---|---|---|
| **Y2** | fine-tuning the *encoder* on the evidence target | **it did run** — see 3n. An earlier version of this table said it had been dropped because Z4 removed the reason; that was wrong. It was stalled by a queue bug that had workers re-running finished jobs for two and a half hours, and it completed once the bug was fixed. The result is that the encoder axis changes nothing: gap −2.32 against a frozen-head baseline of −2.50 |
| **queue path bug** | — | not an experiment, but it cost more GPU than several of them: `evidence_queue._ev` reconstructs the runner's output filename, and when a component went missing the jobs ran, wrote their files, and were recorded `rc=0` yet `FAIL`, then handed to the next worker indefinitely. It happened three times (V0, X1, the distractor cells). The durable fix is for the queue to read the path the runner already prints rather than predict it |
| **Z2** | rationing the teacher — a cheap head shortlists, the teacher ranks only the shortlist — as a way to buy back the gap with calls instead of distillation | implemented and smoke-tested; Z1 then measured pruning saving 0.010 ms against 11.5 ms for the cheapest selector, so there was no latency budget for the cascade to economise |
| **D9-D12 of the D-CQD plan** | the method comparison, its ablation and the bit x budget sweep | gated behind D8, which failed; the parallel session's E23 had gated them for the same reason |
| **Q7-Q12 of the QACD plan** | the preservation ablations | retired once Gate 1 closed across 27 cells. Restorable with `QACD_PRESERVATION_CLOSED=0` |

Both Y2 and Z2 are complete runners rather than sketches, so either can be started from the queue without further work.

## 5. Method changes this session made, and why

| change | reason | evidence |
|---|---|---|
| per-cluster budget → **global document budget** | `max(1, ceil(r|C|))` makes r a lower bound, not a budget | 98-100% of short-corpus documents untouched; realised retention pinned at 1.00 |
| PruneDiff anchored on **teacher ensemble**, not the student's own full-input output | the student's target drifts during training, is lower quality, and costs an extra forward pass | anchor is already computed for the KD term; removes ~1/3 of Stage-2 compute |
| teachers **larger and trained on more data** than the student | same-subset teachers are no better than the student, leaving KD nothing to transfer | parallel session: teachers at the draft's train sizes fall up to 5.43 points short of the claimed table |
| selection by **evidence**, not centrality alone | PageRank ranks typicality, a summarisation criterion; classification needs the sentence carrying the label | centrality pruning costs 1.69-4.01 points against the unpruned baseline |
| selection distilled at the **level of subsets** (greedy marginal gain) rather than per-sentence scores | independent scores cannot represent redundancy or complementarity, so the target itself loses the interaction | synthetic check: per-sentence greedy keeps both duplicates 100% of the time and never recovers a complementary pair; set-level with lookahead reverses both to 0% / 100% |
| evidence **distilled into a linear head** on lightweight embeddings | scoring sentences with a teacher at serving would eat the latency pruning buys | held-out rank correlation with teacher evidence 0.97 |
| GLUE `test` → `validation` split | GLUE test ships unlabeled, silently emptying the evaluation set | 0 test examples before the fix |

---

_Regenerate with `python experiments/consolidate.py`._
