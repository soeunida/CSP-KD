"""Check that re-running seed 42 reproduced the numbers it replaced.

The s42 cells were re-run only to add the per-document dump; nothing about the
computation changed. If the aggregate AUROCs come back different, then something
in the pipeline is not seed-determined and every seed-level comparison in the
gate table is standing on sand -- so this is worth failing loudly on rather than
assuming.

Compares results/t4_gate/<ds>__r0.3__s42.json against the copy kept in
results/t4_gate/pre_dump/.

    python experiments/check_s42_reproduction.py
"""

from __future__ import annotations

import json
import os
import sys

TOL = 1e-9


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = os.path.join(root, "results/t4_gate")
    old_dir = os.path.join(d, "pre_dump")
    if not os.path.isdir(old_dir):
        print("# no pre_dump/ backup to compare against")
        return 1

    worst = 0.0
    n_cmp = n_missing = 0
    bad = []
    for name in sorted(os.listdir(old_dir)):
        old_p, new_p = os.path.join(old_dir, name), os.path.join(d, name)
        if not os.path.exists(new_p):
            print(f"{name}: new run not present yet")
            n_missing += 1
            continue
        old, new = json.load(open(old_p)), json.load(open(new_p))
        if not new.get("E2_per_document"):
            print(f"{name}: re-run has not landed (no dump yet)")
            n_missing += 1
            continue

        for bits in sorted(old.get("E2_risk_prediction", {})):
            o = {r["predictor"]: r for r in old["E2_risk_prediction"][bits]}
            n = {r["predictor"]: r for r in new["E2_risk_prediction"].get(bits, [])}
            for k in sorted(set(o) | set(n)):
                if k not in o or k not in n:
                    bad.append(f"{name} {bits} {k}: present in only one run")
                    continue
                for metric in ("auroc", "auprc"):
                    a, b = o[k].get(metric), n[k].get(metric)
                    if a is None or b is None:
                        continue
                    delta = abs(a - b)
                    worst = max(worst, delta)
                    n_cmp += 1
                    if delta > TOL:
                        bad.append(f"{name} {bits} {k} {metric}: "
                                   f"{a:.6f} -> {b:.6f} (d={delta:.2e})")

            oh = old.get("E1_harmful_cases", {}).get(bits, {}).get("B_harmful")
            nh = new.get("E1_harmful_cases", {}).get(bits, {}).get("B_harmful")
            if oh is not None and nh is not None and oh != nh:
                bad.append(f"{name} {bits} B_harmful: {oh} -> {nh}")

    print(f"\ncompared {n_cmp} metric values; largest absolute change {worst:.2e}")
    if n_missing:
        print(f"{n_missing} cell(s) not re-run yet -- rerun this once they land")
    if bad:
        print(f"\n{len(bad)} MISMATCH(ES) -- the run is not seed-deterministic:")
        for line in bad[:40]:
            print("  " + line)
        return 1
    if n_cmp:
        print("all compared values identical: the re-run reproduced the originals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
