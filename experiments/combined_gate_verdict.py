"""Judge each predictor contrast against both noise sources at once.

The paired document bootstrap in `paired_gate_ci.py` answers "would this gap
survive a different sample of documents". It cannot answer "would this gap
survive re-running the same configuration", because every replicate it sees
shares one trained student. Those are different questions and on this pipeline
the second one is the larger of the two: five same-seed imdb runs moved the
harmful count from 2 to 8 and individual AUROCs by up to 0.31.

So both are reported side by side, per cell:

  boot CI      the document-resampling interval on the paired difference
  rep SD       the spread of that same difference across same-seed replicates
  sign flips   whether the difference changes sign between replicates, which is
               the plainest statement that a contrast is not decidable here

A contrast is called SURVIVES only when the bootstrap interval excludes zero and
the replicate spread does not reach zero either. Anything else is reported as
undecided rather than as a null: with 2-15 harmful documents per cell, failing
to resolve a gap is not evidence that the gap is absent.

    python experiments/combined_gate_verdict.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CONTRASTS = [
    ("Q_x_C", "n_sentences_x_C"),
    ("Q_x_C", "consequence_C"),
    ("Q_b", "margin_neg"),
    ("sampled_R", "consequence_C"),
]


def replicate_paths(root: str, ds: str) -> List[str]:
    """Same-seed replicates of one corpus: run1 (pre_dump), run2 (top level), run3+."""
    out = []
    for p in (os.path.join(root, "pre_dump", f"{ds}__r0.3__s42.json"),
              os.path.join(root, f"{ds}__r0.3__s42.json")):
        if os.path.exists(p):
            out.append(p)
    for d in sorted(glob.glob(os.path.join(root, "run*"))):
        p = os.path.join(d, f"{ds}__r0.3__s42.json")
        if os.path.exists(p):
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/t4_gate")
    ap.add_argument("--ci", default="results/t4_gate/paired_ci.json")
    ap.add_argument("--out", default="results/t4_gate/combined_verdict.json")
    args = ap.parse_args()

    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.join(proj, args.dir)
    ci_blob = json.load(open(os.path.join(proj, args.ci)))
    ci = {(c["dataset"], c["bits"], c["a"], c["b"]): c
          for c in ci_blob["contrasts"]}

    datasets = sorted({k[0] for k in ci})
    rows = []
    for ds in datasets:
        paths = replicate_paths(root, ds)
        reps = [json.load(open(p)) for p in paths]
        for bits in ("w4", "w3"):
            aur = []
            for r in reps:
                block = r.get("E2_risk_prediction", {}).get(bits)
                if block:
                    aur.append({x["predictor"]: x["auroc"] for x in block})
            harm = [r["E1_harmful_cases"][bits]["B_harmful"] for r in reps
                    if bits in r.get("E1_harmful_cases", {})]
            print(f"\n=== {ds} {bits}   replicates n={len(aur)}"
                  f"   harmful {harm} ===")
            if len(aur) < 3:
                print("  (fewer than 3 replicates: replicate spread not estimated)")
            print(f"{'contrast':<30}{'boot CI':>22}{'rep mean':>10}"
                  f"{'rep SD':>9}{'flips':>7}  verdict")
            for a, b in CONTRASTS:
                c = ci.get((ds, bits, a, b))
                d = np.array([m[a] - m[b] for m in aur
                              if a in m and b in m], float)
                rep_sd = float(d.std(ddof=1)) if len(d) >= 3 else None
                flips = bool(len(d) >= 2 and d.min() < 0 < d.max())
                boot_sig = bool(c and c["lo"] is not None
                                and not (c["lo"] < 0 < c["hi"]))
                if not c or c["lo"] is None:
                    verdict = "no CI"
                elif rep_sd is None:
                    verdict = "boot only" + (" *" if boot_sig else "")
                elif boot_sig and not flips:
                    verdict = "SURVIVES"
                elif flips:
                    verdict = "undecided (sign flips)"
                else:
                    verdict = "undecided"
                cis = (f"[{c['lo']:+.3f}, {c['hi']:+.3f}]" if c and c["lo"] is not None
                       else "n/a")
                print(f"{a + ' - ' + b:<30}{cis:>22}"
                      f"{(d.mean() if len(d) else float('nan')):>+10.3f}"
                      f"{(rep_sd if rep_sd is not None else float('nan')):>9.3f}"
                      f"{('yes' if flips else 'no'):>7}  {verdict}")
                rows.append({"dataset": ds, "bits": bits, "a": a, "b": b,
                             "n_replicates": len(d),
                             "boot_lo": c["lo"] if c else None,
                             "boot_hi": c["hi"] if c else None,
                             "boot_significant": boot_sig,
                             "replicate_mean": float(d.mean()) if len(d) else None,
                             "replicate_sd": rep_sd, "sign_flips": flips,
                             "verdict": verdict})

    dest = os.path.join(proj, args.out)
    json.dump({"rows": rows}, open(dest, "w"), indent=2)
    print(f"\n# wrote {dest}")
    print("SURVIVES = bootstrap CI excludes zero AND the difference keeps its "
          "sign across same-seed replicates.")
    print("undecided != no effect: harmful counts here are single digits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
