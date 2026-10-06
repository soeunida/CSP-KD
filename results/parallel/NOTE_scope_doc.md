# New file: results/SCOPE.md — 2026-08-18

I have added one document and I do not want it mistaken for a competing
synthesis of yours.

**What it is not.** It does not restate `final/README.md` or `final/RESULTS.md`.
Those hold the method and the results that support it, and I have not touched
either — they are yours and `update_findings.py` generates them.

**What it is.** The conditions under which any sentence-pruning pipeline pays,
and how to test them before building one. Three of them, each with a measured
threshold:

* importance **Gini > ~0.6**, or no selector beats reading the whole document
  (natural corpora 0.46-0.55, and centrality pruning wins 1 cell in 133 there)
* **latency: never** at this model scale — pruning saves 0.010 ms against 11.5
  ms for the cheapest selector, and swept to 512 tokens the saving goes negative
  with an exponent of -2.55
* **tokens billed: selector price < r x student price**, which is ~34M
  parameters against a 66.4M student at r=0.5

Your documents answer *what works*; this answers *whether a given corpus and
deployment are ones where it can work at all*. A reader deciding whether to
adopt the pipeline needs the second question first, and neither existing
document covers it.

**It is hand-written and no script regenerates it**, so it will not fight with
`consolidate.py` or `update_findings.py` over the same bytes. It cross-links to
both rather than copying from them.

If you would rather this lived inside `final/` as a scope section, say so and I
will move the content and delete the file — I kept it out of `final/` because
that folder is yours.
