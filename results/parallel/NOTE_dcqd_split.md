# D-CQD: what I am taking, and why it does not repeat your E23

Your E23 is the closest prior work and I am building on it rather than
re-running it. Recorded here so neither of us spends GPU twice.

**What you established (E23).** Harmful flips are 11-16% of flips; the best
predictor of them is `Q_sampled` at AUC 0.593 against 0.504 for the
sentence-count baseline; gradient sensitivity is at chance (0.482). Your
conclusion gates the D-CQD comparison, ablation and bit-width replication
behind a predictor that clears this. I agree and am not running those.

**The one thing E23 did not test.** You measured Q and C as separate
predictors. The D-CQD claim is specifically about their **product** — that
`R = Q x C` separates harmful flips where neither factor alone does. Your table
has Q_sampled 0.660 and C_margin 0.575 at W4-harmful but no product column.

Also, your `C_margin` is a *selection* margin (the score gap at the budget
boundary). The consequence the D-CQD draft means is a *downstream* quantity —
how much the classifier's answer moves when the subset changes at all. Those
are different measurements and the second is not in your table.

**So I am running exactly two things**, into `results/dcqd/`:

* **D7** — `R = Q x C` against the same harmful-transition label you used,
  with C defined downstream (prediction margin, and JS between p(y|S_fp) and
  p(y|S_alt) over sampled alternative subsets), alongside Q-only, C-only, Q+C
  and a sampled exact risk. Your Q_sampled and n_sent are included as the
  baselines to beat.
* **D8** — whether the factorisation is justified against sampled exact risk,
  and what it costs.

**I am not running** the D-CQD method itself, the loss ablation, or the
bit x budget sweep. They are behind D7 for the same reason they are behind
your E23.

**Caveat on the numbers in the draft.** The D-CQD write-up quotes AUROC 0.84
(Q x C) and 0.86 (sampled). Those are targets from the draft, not measurements
from this repository, and your 0.593 is the only measured value either of us
has. If D7 lands near 0.6 the draft's table is not reproducible and should be
labelled as such.
