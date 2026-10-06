"""Aggregate the four-arm baseline runs into markdown tables.

Reports mean +/- std over seeds, and puts the measured prune ratio next to the
one the paper claims for the same dataset, because the efficiency and accuracy
claims only mean something together.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")

ARM_LABEL = {"baseline": "Baseline (hard, full)",
             "kd": "KD only (full)",
             "prune": "Prune only (pruned)",
             "csp_kd": "CSP-KD (pruned)"}
PAPER_PRUNE = {"imdb": 39.7, "newsgroups": 35.2, "amazon": 24.6,
               "yahoo": 36.8, "ag_news": 18.3}


def ms(xs: List[float]) -> str:
    a = np.asarray([x for x in xs if x is not None], float)
    if a.size == 0:
        return "—"
    return f"{a.mean()*100:.2f}±{a.std(ddof=0)*100:.2f}" if a.max() <= 1.0 \
        else f"{a.mean():.2f}±{a.std(ddof=0):.2f}"


def main() -> None:
    runs: List[dict] = []
    for p in sorted(glob.glob(os.path.join(RES, "baseline_*.json"))):
        with open(p) as f:
            runs.extend(json.load(f).get("runs", []))
    runs = [r for r in runs if "error" not in r]
    if not runs:
        print("no completed runs yet"); return

    by_ds: Dict[str, List[dict]] = {}
    for r in runs:
        by_ds.setdefault(r["dataset"], []).append(r)

    L = ["# CSP-KD reproduction — four-arm baseline", "",
         "Independent reimplementation. Teachers are BERT-base + RoBERTa-base "
         "trained on a larger disjoint pool; the student is DistilBERT. Arms "
         "trained on pruned inputs are **evaluated on pruned inputs**, which is "
         "the configuration the efficiency claim refers to.", "",
         "| dataset | seeds | arm | accuracy | macro-F1 | eval input | PruneDiff |",
         "|---|---:|---|---:|---:|---|---:|"]
    for ds, rs in sorted(by_ds.items()):
        seeds = sorted(r["seed"] for r in rs)
        for arm in ("baseline", "kd", "prune", "csp_kd"):
            got = [r["arms"][arm] for r in rs if arm in r.get("arms", {})]
            if not got:
                continue
            L.append(f"| {ds} | {len(seeds)} | {ARM_LABEL[arm]} | "
                     f"{ms([g['accuracy'] for g in got])} | "
                     f"{ms([g['macro_f1'] for g in got])} | "
                     f"{got[0]['eval_input']} | "
                     f"{np.mean([g['prunediff_eval'] for g in got]):.4f} |")
    L.append("")

    L += ["## Deltas (percentage points, vs. the arm above the comparison)", "",
          "| dataset | KD − Baseline | Prune − Baseline | CSP-KD − KD | CSP-KD − Prune |",
          "|---|---:|---:|---:|---:|"]
    for ds, rs in sorted(by_ds.items()):
        def acc(arm):
            v = [r["arms"][arm]["accuracy"] for r in rs if arm in r.get("arms", {})]
            return float(np.mean(v)) * 100 if v else None
        b, k, p, c = acc("baseline"), acc("kd"), acc("prune"), acc("csp_kd")
        def d(x, y):
            return f"{x-y:+.2f}" if (x is not None and y is not None) else "—"
        L.append(f"| {ds} | {d(k,b)} | {d(p,b)} | {d(c,k)} | {d(c,p)} |")
    L.append("")

    L += ["## Pruning actually achieved vs. claimed", "",
          "| dataset | sentences kept | tokens full → pruned | measured prune % | "
          "paper prune % | teacher disagreement |", "|---|---:|---:|---:|---:|---:|"]
    for ds, rs in sorted(by_ds.items()):
        pr = [r["pruning"] for r in rs]
        L.append(f"| {ds} | {np.mean([x['sent_retention'] for x in pr]):.3f} | "
                 f"{np.mean([x['tokens_full'] for x in pr]):.0f} → "
                 f"{np.mean([x['tokens_pruned'] for x in pr]):.0f} | "
                 f"**{np.mean([x['prune_ratio_pct'] for x in pr]):.1f}%** | "
                 f"{PAPER_PRUNE.get(ds, '—')}% | "
                 f"{np.mean([r['teacher_disagreement'] for r in rs]):.4f} |")
    L.append("")

    out = os.path.join(RES, "RESULTS_baseline.md")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n# wrote {out}")


if __name__ == "__main__":
    main()
