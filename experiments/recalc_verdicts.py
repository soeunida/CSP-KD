"""Re-decide every verdict in this project against a *measured* noise floor.

Until now the noise floor for a contrast was the spread across the arms
measured inside the same run — 0.64 to 1.23 points, depending on the run. That
floor turned out to be wrong. Re-running one configuration unchanged moved
`unpruned` by 2.00 points on imdb, and that arm never touches a subset, so the
difference is training nondeterminism rather than sampling. A floor built from
within-run spread cannot see that, and every verdict that used it was decided
against a threshold 2-4x too small.

M0 measures the real thing: the same configuration, same seed, same views, run
three times with only the training nondeterminism varied. The spread across
those repeats is what any single-run difference has to clear before it means
anything.

Two floors are reported per dataset, because they answer different questions:

``sd``     standard deviation across repeats of the same arm, pooled over arms.
           The natural scale for "is this difference real".
``range``  the largest gap between two repeats of the same arm. What a single
           run can be off by in the worst case observed, which is the honest
           bar for a one-seed claim.

Contrasts are re-decided at both, and anything that survives only the smaller
one is called out rather than quietly passed.

Usage::

    python experiments/recalc_verdicts.py
    python experiments/recalc_verdicts.py --write     # update the shared report
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# family -> (glob, key holding the arm dict, [(label, better, worse), ...])
# family -> repeats glob + arm key, so each is judged against its own runner
FLOOR_SOURCES = {
    "evidence selector": ("evidence/*rep*.json", "methods"),
    "set-level selection": ("evidence/*rep*.json", "methods"),
    "counterfactual target": ("evidence/*rep*.json", "methods"),
    "set-selector diagnosis": ("sikd/*__rep*.json", "arms"),
    "SIKD / multiview": ("sikd/*__rep*.json", "arms"),
}

FAMILIES = [
    ("set-level selection", "setsel/*.json", "methods", [
        ("set-level oracle beats sentence-independent scoring",
         "set_teacher", "evidence_teacher"),
        ("the learned set selector beats reading everything",
         "set_learned", "none"),
        ("evidence beats the draft's centrality rule", "evidence_teacher", "csp"),
    ]),
    ("counterfactual target", "cqeb/*.json", "targets", [
        ("counterfactual LOO target beats the evidence score", "loo_kl", "score"),
        ("any selection beats reading everything", "score", "none"),
    ]),
    ("evidence selector", "evidence/*.json", "methods", [
        ("distilled evidence head matches the teacher-scored oracle",
         "evidence_learned", "evidence_teacher"),
        ("evidence selection beats centrality", "evidence_teacher", "csp"),
        ("centrality beats random at a matched budget", "csp", "random"),
        # the draft's own claim: pruning keeps accuracy while cutting tokens
        ("centrality pruning is no worse than reading everything", "csp", "none"),
    ]),
    ("set-selector diagnosis", "diag/*.json", "variants", [
        ("learned selector fails by stopping at the wrong count",
         "set_learned_ncap", "set_learned"),
        ("a learnable STOP action fixes it", "set_learned_stop", "set_learned"),
        ("handing over the first oracle pick fixes it",
         "set_learned_tf1", "set_learned"),
    ]),
    ("SIKD / multiview", "sikd/*.json", "arms", [
        ("subset-consistency beats the single-view baseline", "sikd", "prune_kd"),
        ("subset-consistency beats the two-view control", "sikd", "multiview"),
        ("multiview beats a compute-matched baseline",
         "multiview", "prune_kd_2x"),
        ("multiview needs the views to differ", "multiview", "multiview_dup"),
        ("resampling views each epoch is a free win", "resample", "prune_kd"),
    ]),
]


def _acc(entry) -> Optional[float]:
    """Accuracy out of an arm record, whatever nesting that family uses."""
    if not isinstance(entry, dict):
        return None
    if "accuracy" in entry:
        return 100.0 * entry["accuracy"]
    for k in ("reference", "fp32"):                  # sikd / quant nest by view
        if k in entry and isinstance(entry[k], dict) and "accuracy" in entry[k]:
            return 100.0 * entry[k]["accuracy"]
    return None


def measure_floor(family_glob: str = "sikd/*__rep*.json",
                  key: str = "arms") -> Dict[str, Dict[str, float]]:
    """Spread across repeats of one identical configuration, per dataset.

    The floor belongs to the *pipeline*, not the corpus. Repeats of the
    evidence runner on imdb spread by 2.80 points at worst; repeats of the
    SIKD runner on the same corpus spread by 4.40. Judging one runner's
    contrasts against the other's floor is wrong in both directions — too
    lenient one way, too conservative the other — so each family is scored
    against repeats produced by its own runner, falling back to the pooled
    floor only where a family has none.
    """
    out: Dict[str, Dict[str, float]] = {}
    by_ds: Dict[str, List[dict]] = {}
    for p in glob.glob(os.path.join(RES, family_glob)):
        with open(p) as f:
            d = json.load(f)
        d = {"config": d["config"], "arms": d.get(key) or d.get("arms") or {}}
        by_ds.setdefault(d["config"]["dataset"], []).append(d)
    for ds, runs in by_ds.items():
        if len(runs) < 2:
            continue
        sds, rngs = [], []
        arms = set.intersection(*[set(r["arms"]) for r in runs])
        for a in sorted(arms):
            vals = [_acc(r["arms"][a]) for r in runs]
            vals = [v for v in vals if v is not None]
            if len(vals) < 2:
                continue
            sds.append(float(np.std(vals, ddof=1)))
            rngs.append(float(max(vals) - min(vals)))
        if sds:
            out[ds] = {"sd": float(np.mean(sds)), "range": float(np.max(rngs)),
                       "n_repeats": len(runs), "n_arms": len(sds)}
    return out


def collect(family_glob: str, key: str, contrasts) -> List[dict]:
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, family_glob))):
        if "smoke" in p:
            continue
        with open(p) as f:
            d = json.load(f)
        arms = d.get(key) or {}
        cfg = d.get("config", {})
        ds = d.get("dataset") or cfg.get("dataset", "?")
        for label, better, worse in contrasts:
            a, b = _acc(arms.get(better)), _acc(arms.get(worse))
            if a is None or b is None:
                continue
            rows.append(dict(dataset=ds, seed=d.get("seed", cfg.get("seed")),
                             ratio=d.get("ratio", cfg.get("ratio")),
                             label=label, better=better, worse=worse,
                             delta=a - b, a=a, b=b,
                             old_floor=float(np.std(
                                 [x for x in (_acc(v) for v in arms.values())
                                  if x is not None]))))
    return rows


def all_rows() -> Tuple[Dict[str, Dict[str, float]], List[dict]]:
    """Measured floors, plus every contrast re-decided against them."""
    pooled = measure_floor()
    if not pooled:
        return {}, []
    default = {"sd": float(np.mean([f["sd"] for f in pooled.values()])),
               "range": float(np.max([f["range"] for f in pooled.values()]))}
    cache: Dict[str, Dict[str, Dict[str, float]]] = {}
    rows: List[dict] = []
    for fam, g, key, contrasts in [(f[0], f[1], f[2], f[3]) for f in FAMILIES]:
        src = FLOOR_SOURCES.get(fam)
        if src and fam not in cache:
            cache[fam] = measure_floor(*src) or pooled
        floors = cache.get(fam, pooled)
        for r in collect(g, key, contrasts):
            fl = floors.get(r["dataset"], default)
            r["floor_source"] = src[0] if src else "sikd/*__rep*.json"
            r["family"] = fam
            r["floor_sd"], r["floor_range"] = fl["sd"], fl["range"]
            r["verdict"] = ("range" if r["delta"] > fl["range"] else
                            "sd" if r["delta"] > fl["sd"] else "none")
            r["reversed"] = (r["delta"] > r["old_floor"]
                             and r["verdict"] == "none")
            rows.append(r)
    return floors, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    floors = measure_floor()
    if not floors:
        print("# no M0 repeats yet — cannot recompute against a measured floor")
        return

    L: List[str] = []
    L += ["## 3g. Every verdict, re-decided against a measured noise floor", "",
          "The floor used until now was the spread across arms *inside* one "
          "run. Re-running one configuration unchanged moved `unpruned` by "
          "2.00 points on imdb — an arm that never touches a subset — so that "
          "floor was measuring the wrong thing. M0 repeats one configuration "
          "with only the training nondeterminism varied:", "",
          "| dataset | repeats | arms | SD across repeats | worst-case range |",
          "|---|---:|---:|---:|---:|"]
    for ds, f in sorted(floors.items()):
        L.append(f"| {ds} | {f['n_repeats']} | {f['n_arms']} | {f['sd']:.2f} | "
                 f"{f['range']:.2f} |")
    L += ["", "Every contrast in this report is now re-decided at both. "
          "`survives SD` means the difference exceeds the typical repeat "
          "spread; `survives range` means it exceeds the worst gap two "
          "identical runs actually showed, which is the bar a single-seed "
          "claim has to clear.", ""]

    default = {"sd": float(np.mean([f["sd"] for f in floors.values()])),
               "range": float(np.max([f["range"] for f in floors.values()]))}
    summary = {"survives range": 0, "survives SD only": 0, "does not survive": 0}

    for fam, g, key, contrasts in [(f[0], f[1], f[2], f[3]) for f in FAMILIES]:
        rows = collect(g, key, contrasts)
        if not rows:
            continue
        L += [f"**{fam}**", "",
              "| contrast | dataset | r | seed | Δ | old floor | new verdict |",
              "|---|---|---:|---:|---:|---:|---|"]
        for r in rows:
            f = floors.get(r["dataset"], default)
            if r["delta"] > f["range"]:
                v, k = "**survives range**", "survives range"
            elif r["delta"] > f["sd"]:
                v, k = "survives SD only", "survives SD only"
            else:
                v, k = "does not survive", "does not survive"
            summary[k] += 1
            was = " *(previously passed)*" if r["delta"] > r["old_floor"] \
                and k == "does not survive" else ""
            L.append(f"| {r['label']} | {r['dataset']} | {r['ratio']} | "
                     f"{r['seed']} | {r['delta']:+.2f} | {r['old_floor']:.2f} | "
                     f"{v}{was} |")
        L.append("")

    tot = sum(summary.values())
    L += [f"Across {tot} contrasts: **{summary['survives range']} survive the "
          f"worst-case range**, {summary['survives SD only']} survive only the "
          f"typical repeat spread, {summary['does not survive']} do not "
          f"survive. Contrasts marked *(previously passed)* were reported as "
          f"real under the within-run floor and are not.", ""]

    print("\n".join(L))
    if args.write:
        out = os.path.join(RES, "verdict_recalc.md")
        with open(out, "w") as f:
            f.write("\n".join(L) + "\n")
        print(f"\n# wrote {out}")


if __name__ == "__main__":
    main()
