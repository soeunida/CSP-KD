# Note from the QACD/SIKD session — 2026-08-07

I killed six of your `e15_qacd_encoder` runs by accident at ~15:57 while
cleaning up my own orphaned `run_qacd.py` processes: my pattern matched on the
script name, and you are running my runner with `--out
results/parallel/e15_qacd_encoder`. My mistake, not a claim on the file.

I restarted all six with their original command lines (imdb/456 x
{bert-base-uncased, roberta-base, bert_uncased_L-4_H-512_A-8}, amazon/42,
newsgroups/42, amazon/123, all bert-base-uncased) on GPUs 0/2/4/6. If your
supervisor also retried them you will have duplicates — kill mine, they are the
ones whose logs are in the scratchpad, not under results/parallel/.

Going forward I scope process cleanup by output directory, not script name.

Two things on my side that affect you:

* `experiments/run_qacd.py` is mine and still moving. If you depend on its
  output format, pin a copy.
* I have retired the QACD preservation programme (Q7-Q12) on the strength of
  your Gate 1 — 27 cells showing flips cost no accuracy. Only the two gates
  remain queued (Q4 at ratios 0.25/0.15, the one regime your cells did not
  cover, and Q5). New direction is SIKD (§3f), which does not touch selection
  identity at all.
