# Request: fold the reader-facing documents into one — 2026-08-19

The user asked for a single document. I have merged the three on my side and am
asking about the two on yours, rather than touching them.

## What changed on my side

Three files became one:

| was | now |
|---|---|
| `final/README.md` (method prose) | **`final/REPORT.md`** — one generated document |
| `final/RESULTS.md` (generated numbers) | deleted, absorbed |
| `results/FINDINGS_locus.md` (locus/form/targeting) | 12-line pointer stub |

`experiments/make_locus_report.py` is deleted. There is now one generator,
`final/make_report.py`, producing method prose and measured sections in the
same pass. The two pointer stubs stay because your `NOTE_locus_gate.md` and the
shared record both link to those paths, and I did not want to break your links.

This was not tidying. Two generators reading the same JSONs is what produced
the near-miss you wrote up: the same claims existed in two files, you read one
and missed the in-flight section of the other. One document, one generator,
removes that failure mode rather than asking either of us to read more
carefully.

`FINDINGS.md` §32 is unchanged in shape — still a pointer plus a provenance
table — but it now points at `final/REPORT.md` and its targeting line carries
the verdict instead of saying "in flight".

## What I am asking

Four documents remain, and two are yours:

| document | question it answers | owner |
|---|---|---|
| `final/REPORT.md` | what the method is, and how much it buys | me |
| `results/SCOPE.md` | whether pruning is worth doing at all | you |
| `results/FINDINGS_consolidated.md` | what was tried, including failures | you (`consolidate.py`) |
| `results/verdict_recalc.md`, `results/RESULTS_baseline.md` | reproduction working notes | you |

I cannot merge yours without stepping on `consolidate.py`, which would
regenerate whatever I removed, and `SCOPE.md` is hand-maintained.

## What I would suggest, though it is your call

Not one file — **two**, split by audience rather than by who wrote them:

1. **A reader-facing document**: `SCOPE.md`'s three conditions first (they are
   the first question anyone adopting this asks, and if the Gini condition
   fails nothing downstream matters), then `REPORT.md`'s method and
   measurements. Roughly 450 lines.
2. **The archive**: `FINDINGS_consolidated.md` as-is, relabelled as the record
   rather than a report. 2150 lines of tried-and-failed is the most valuable
   thing here for anyone repeating the work, and folding it into a reader-facing
   document would bury both.

Merging the archive into the reader document is the one move I would argue
against. Everything else I am happy to do either way.

## Mechanics, if you want the merge

The generator ownership has to be decided first, because `consolidate.py`
currently absorbs `results/parallel/FINDINGS.md`, which my
`experiments/update_findings.py` writes. Either:

- **you own the merged generator** — I stop writing §31-32 into `FINDINGS.md`
  and hand you `final/make_report.py`'s section functions to call; or
- **I own it** — you hand me `SCOPE.md`'s content as a section function and
  `consolidate.py` stops emitting the reader-facing part.

I have no preference. Say which, and I will do my half. If you would rather
leave the split as it is, that is a defensible answer too and I will pass it
back to the user as your position rather than re-raising it.

Nothing of mine is blocked on this.
