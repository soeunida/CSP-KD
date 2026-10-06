"""Paired confidence intervals for the gate-predictor contrasts.

The predictor table is read as a ranking, but the gaps that carry the paper's
argument are small and every cell has 5-15 harmful positives. Comparing two
predictors by their separately-reported AUROCs discards the fact that both were
scored on the *same* documents, which is exactly the pairing that makes a small
gap testable. This resamples documents -- not seeds -- and recomputes both
AUROCs on each resample, so the interval is on the difference.

Seeds are combined by averaging the per-seed difference within each bootstrap
replicate: one resample is drawn per seed, the difference is computed per seed,
and the mean across seeds is the replicate statistic. Resampling seeds instead
would put the interval on a population of three.

Bootstrap replicates where either predictor has an undefined AUROC (a resample
with no harmful document, which happens often at 3% prevalence) are dropped, and
the number dropped is reported: at these prevalences it is not a rounding detail.

    python experiments/paired_gate_ci.py --dir results/t4_gate \
        --contrasts Q_x_C:n_sentences_x_C,Q_x_C:consequence_C
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.run_decision_risk_gate import auroc  # noqa: E402


def load_cells(d: str, ratio: float) -> Dict[Tuple[str, str], List[dict]]:
    """(dataset, bits) -> one entry per seed carrying scores and labels."""
    cells: Dict[Tuple[str, str], List[dict]] = {}
    skipped: List[str] = []
    for path in sorted(glob.glob(os.path.join(d, "*.json"))):
        blob = json.load(open(path))
        cfg = blob.get("config", {})
        # location-resolved runs quantize a different thing and are not
        # comparable to the deployment cells, so they stay out of the pool
        if cfg.get("where", "both") != "both" or cfg.get("ratio") != ratio:
            continue
        raw = blob.get("E2_per_document")
        if not raw:
            skipped.append(os.path.basename(path))
            continue
        for bits, payload in raw.items():
            cells.setdefault((cfg["dataset"], bits), []).append({
                "seed": cfg["seed"],
                "y": np.asarray(payload["harmful"], int),
                "scores": {k: np.asarray(v, float)
                           for k, v in payload["scores"].items()},
            })
    if skipped:
        print(f"# {len(skipped)} file(s) have no per-document dump and are "
              f"excluded (predate the dump): {', '.join(skipped[:6])}"
              + (" ..." if len(skipped) > 6 else ""))
    return cells


def paired_ci(entries: List[dict], a: str, b: str, n_boot: int, seed: int
              ) -> Optional[dict]:
    """Bootstrap the mean-over-seeds AUROC difference a - b."""
    usable = [e for e in entries if a in e["scores"] and b in e["scores"]]
    if not usable:
        return None
    point = []
    for e in usable:
        da, db = auroc(e["scores"][a], e["y"]), auroc(e["scores"][b], e["y"])
        if np.isnan(da) or np.isnan(db):
            return None
        point.append(da - db)

    rng = np.random.default_rng(seed)
    reps, dropped = [], 0
    for _ in range(n_boot):
        per_seed = []
        for e in usable:
            n = len(e["y"])
            idx = rng.integers(0, n, n)
            y = e["y"][idx]
            if y.sum() == 0 or y.sum() == n:
                per_seed = None
                break
            per_seed.append(auroc(e["scores"][a][idx], y)
                            - auroc(e["scores"][b][idx], y))
        if per_seed is None:
            dropped += 1
            continue
        reps.append(float(np.mean(per_seed)))
    if len(reps) < 100:
        return {"a": a, "b": b, "n_seeds": len(usable),
                "mean_diff": float(np.mean(point)), "lo": None, "hi": None,
                "n_boot_used": len(reps), "n_boot_dropped": dropped}
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"a": a, "b": b, "n_seeds": len(usable),
            "mean_diff": float(np.mean(point)),
            "lo": float(lo), "hi": float(hi),
            "n_boot_used": len(reps), "n_boot_dropped": dropped}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/t4_gate")
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--contrasts",
                    default="Q_x_C:n_sentences_x_C,Q_x_C:consequence_C,"
                            "Q_x_C:sampled_R,Q_b:margin_neg,"
                            "sampled_R:consequence_C")
    ap.add_argument("--out", default="results/t4_gate/paired_ci.json")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cells = load_cells(os.path.join(root, args.dir), args.ratio)
    if not cells:
        print("# no cells with per-document dumps found")
        return 1

    pairs = [tuple(c.split(":")) for c in args.contrasts.split(",") if ":" in c]
    out = []
    for (ds, bits) in sorted(cells):
        entries = cells[(ds, bits)]
        seeds = sorted(e["seed"] for e in entries)
        pos = [int(e["y"].sum()) for e in entries]
        print(f"\n=== {ds} {bits}  seeds {seeds}  harmful per seed {pos} ===")
        print(f"{'contrast':<34}{'mean d':>9}{'95% CI':>22}{'boot kept':>11}")
        for a, b in pairs:
            r = paired_ci(entries, a, b, args.n_boot, args.seed)
            if r is None:
                print(f"{a} - {b:<20}{'n/a (predictor absent or AUROC undefined)':>40}")
                continue
            r.update(dataset=ds, bits=bits, seeds=seeds, harmful_per_seed=pos)
            out.append(r)
            ci = (f"[{r['lo']:+.3f}, {r['hi']:+.3f}]"
                  if r["lo"] is not None else "too few valid replicates")
            star = "" if r["lo"] is None or (r["lo"] < 0 < r["hi"]) else "  *"
            print(f"{a + ' - ' + b:<34}{r['mean_diff']:>+9.3f}{ci:>22}"
                  f"{r['n_boot_used']:>11}{star}")
    print("\n* = 95% CI excludes zero")

    dest = os.path.join(root, args.out)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    json.dump({"config": vars(args), "contrasts": out}, open(dest, "w"), indent=2)
    print(f"# wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
