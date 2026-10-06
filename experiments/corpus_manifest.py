"""Corpus manifest: split sizes and exchange eligibility, without training.

Two numbers the prunability audit does not produce and the paper's corpus table
needs.

**Split sizes.** Taken from the same `SPECS` and `load_dataset_split` the
experiments use, so the counts are what the runs actually saw rather than the
size of the upstream dataset. `Fit` is the slice used to fit gate parameters
(the calibration split carved out of train), reported separately from the
portion the student trains on.

**Exchange eligibility.** A boundary exchange -- the event the risk formulation
is about -- requires a document where the budget cut has something on both
sides: at least one sentence kept and at least one dropped. Documents that keep
everything cannot flip, and neither can documents reduced to a single retained
sentence with nothing admissible to swap in. Reporting the eligible fraction
matters because every per-document rate in the paper is a rate over documents
where the event is possible at all; on corpora where most documents are
ineligible, a small overall flip rate can coexist with a large rate among the
documents that can actually flip.

    python experiments/corpus_manifest.py --datasets imdb,newsgroups,amazon --ratio 0.3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from cspkd.data import SPECS, load_dataset_split  # noqa: E402
from cspkd.utils import save_json  # noqa: E402


def eligibility(n_sent: int, ratio: float) -> tuple:
    """(kept, dropped) under the retention rule n = max(1, ceil(r * n_sent))."""
    kept = max(1, math.ceil(ratio * n_sent))
    kept = min(kept, n_sent)
    return kept, n_sent - kept


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ag_news,sst2,mrpc,imdb,newsgroups,amazon")
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--fit-frac", type=float, default=0.2,
                    help="fraction of train held out to fit gate parameters")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/corpus_manifest.json")
    args = ap.parse_args()

    rows = []
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if ds not in SPECS:
            print(f"# skip {ds}: not in SPECS")
            continue
        try:
            train, test, meta = load_dataset_split(ds, seed=args.seed)
        except Exception as e:
            print(f"# skip {ds}: {type(e).__name__}: {str(e)[:70]}")
            continue

        n_fit = int(round(args.fit_frac * len(train)))
        row = {
            "dataset": ds,
            "ratio": args.ratio,
            "n_train_total": len(train),
            "n_student_train": len(train) - n_fit,
            "n_fit": n_fit,
            "n_eval": len(test),
            "n_labels": meta.get("n_labels"),
        }

        elig = zero_range = single = 0
        sent_counts = []
        for ex in train:
            # Example already carries the segmentation the pipeline used, so
            # we read it rather than re-splitting and risking a mismatch.
            ns = int(ex.n_sentences)
            sent_counts.append(ns)
            kept, dropped = eligibility(ns, args.ratio)
            if ns <= 1:
                single += 1
            if dropped == 0:
                zero_range += 1          # nothing to swap in: cannot flip
            elif kept >= 1 and dropped >= 1:
                elig += 1
        n = max(len(sent_counts), 1)
        row.update({
            "n_scored": len(sent_counts),
            "sent_mean": sum(sent_counts) / n,
            "pct_single_sentence": 100.0 * single / n,
            "pct_zero_range": 100.0 * zero_range / n,
            "pct_exchange_eligible": 100.0 * elig / n,
        })
        rows.append(row)
        print(f"{ds:<12} train {row['n_student_train']:>5} + fit {n_fit:>4} | "
              f"eval {row['n_eval']:>4} | exchange-eligible "
              f"{row['pct_exchange_eligible']:>5.1f}% | zero-range "
              f"{row['pct_zero_range']:>5.1f}%")

    root = os.path.dirname(_HERE)
    out = os.path.join(root, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "rows": rows}, out)
    print(f"# wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
