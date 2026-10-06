"""Wait for the three one-seed gates, then confirm only the ones that passed.

Running three seeds for a direction that failed its gate wastes GPU on a
question already answered, so the seed budget is spent conditionally. The pass
rule is fixed here rather than chosen after the numbers land:

    a gate passes if its headline contrast is positive AND larger than the
    spread across the arms it is compared against.

With one seed there is no seed spread, so the within-run spread across arms is
used as the noise floor. That is deliberately conservative: it will refuse a
gate whose effect is smaller than the differences between the controls, which
is exactly the regime where a single seed cannot tell them apart.

Each gate's headline contrast:

  cqeb   `loo` − `score`        does a counterfactual target select better?
  setsel `set_teacher` − `evidence_teacher`
                                does modelling interaction beat independence?
  quant  FP32 − INT4 accuracy   does quantized selection cost accuracy?

Passing gates are queued at seeds 123 and 456, at most ``--max-parallel`` at a
time because the box is already oversubscribed, and the shared report is
regenerated after each finished run.

Usage: ``python experiments/confirm_gates.py --max-parallel 2``
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PY = os.environ.get("CSPKD_PYTHON",
                    "/home/soeun/anaconda3/envs/pqclean/bin/python")

GATES = {
    "cqeb": dict(
        glob=os.path.join(RES, "cqeb", "*.json"),
        runner="run_counterfactual_target.py",
        outdir="results/cqeb",
        # loo_kl, not the gold-class LOO: that variant reads the test
        # label to choose sentences and scored 98.00 for that reason.
        arms_key="targets", better="loo_kl", worse="score",
        label="counterfactual target beats the evidence score"),
    "setsel": dict(
        glob=os.path.join(RES, "setsel", "*.json"),
        runner="run_set_selection.py",
        outdir="results/setsel",
        arms_key="methods", better="set_teacher", worse="evidence_teacher",
        label="set-level oracle beats sentence-independent scoring"),
    "quant": dict(
        glob=os.path.join(RES, "quant", "accuracy", "*.json"),
        runner="gate_quant_accuracy.py",
        outdir="results/quant/accuracy",
        arms_key=None, better="fp32", worse="int4",
        label="quantized selection costs accuracy"),
}


def _acc(d: dict, key: Optional[str], name: str) -> Optional[float]:
    if key is None:                      # quant: nested selector -> variant
        for sel, rows in d.get("selectors", {}).items():
            if name in rows:
                return 100.0 * rows[name]["accuracy"]
        return None
    arms = d.get(key, {})
    return 100.0 * arms[name]["accuracy"] if name in arms else None


def _spread(d: dict, key: Optional[str]) -> float:
    """Noise floor from the spread across arms measured in the same run."""
    vals = []
    if key is None:
        for rows in d.get("selectors", {}).values():
            vals += [100.0 * v["accuracy"] for v in rows.values()]
    else:
        vals = [100.0 * v["accuracy"] for v in d.get(key, {}).values()]
    return float(np.std(vals)) if len(vals) > 1 else float("inf")


def evaluate_gate(name: str) -> Tuple[str, str]:
    g = GATES[name]
    files = sorted(p for p in glob.glob(g["glob"]) if "smoke" not in p)
    if not files:
        return "missing", "no result file"
    with open(files[0]) as f:
        d = json.load(f)
    a = _acc(d, g["arms_key"], g["better"])
    b = _acc(d, g["arms_key"], g["worse"])
    if a is None or b is None:
        return "missing", f"arm not present ({g['better']} / {g['worse']})"
    delta, floor = a - b, _spread(d, g["arms_key"])
    msg = (f"{g['better']} {a:.2f} vs {g['worse']} {b:.2f} -> {delta:+.2f} "
           f"(arm spread {floor:.2f})")
    if delta > floor:
        return "pass", msg
    return "fail", msg


def launch(name: str, seed: int, gpu: int) -> subprocess.Popen:
    g = GATES[name]
    log = os.path.join(RES, "confirm_logs", f"{name}__s{seed}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [PY, os.path.join(ROOT, "experiments", g["runner"]),
           "--dataset", "imdb", "--seed", str(seed), "--ratio", "0.5"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    with open(log, "w") as f:
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)


def regenerate() -> None:
    subprocess.run([PY, os.path.join(ROOT, "experiments", "consolidate.py")],
                   capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="123,456")
    ap.add_argument("--gpus", default="1,2,5")
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--poll", type=int, default=120)
    args = ap.parse_args()

    print("# waiting for the one-seed gates to finish", flush=True)
    pats = ["run_counterfactual_targe[t]", "run_set_selectio[n]",
            "gate_quant_accurac[y]"]
    while True:
        busy = [p for p in pats
                if subprocess.run(["pgrep", "-f", p],
                                  capture_output=True).returncode == 0]
        if not busy:
            break
        time.sleep(args.poll)
    regenerate()

    verdicts = {n: evaluate_gate(n) for n in GATES}
    print("\n# gate verdicts (1 seed, provisional)")
    for n, (v, msg) in verdicts.items():
        print(f"  {n:8s} {v.upper():8s} {GATES[n]['label']}\n           {msg}")

    passing = [n for n, (v, _) in verdicts.items() if v == "pass"]
    if not passing:
        print("\n# no gate passed -> not spending seeds. "
              "The measured direction is that none of the three reformulations "
              "is supported at this scale.", flush=True)
        regenerate()
        return

    jobs = [(n, s) for n in passing
            for s in (int(x) for x in args.seeds.split(","))]
    gpus = [int(g) for g in args.gpus.split(",")]
    print(f"\n# confirming {passing} at seeds {args.seeds} "
          f"({len(jobs)} runs, {args.max_parallel} at a time)", flush=True)

    running: List[Tuple[subprocess.Popen, str, int, int]] = []
    gi = 0
    while jobs or running:
        while jobs and len(running) < args.max_parallel:
            n, s = jobs.pop(0)
            gpu = gpus[gi % len(gpus)]; gi += 1
            print(f"  START {n} seed={s} gpu={gpu}", flush=True)
            running.append((launch(n, s, gpu), n, s, gpu))
        time.sleep(args.poll)
        still = []
        for p, n, s, gpu in running:
            if p.poll() is None:
                still.append((p, n, s, gpu))
            else:
                print(f"  DONE({p.returncode}) {n} seed={s}", flush=True)
                regenerate()
        running = still

    regenerate()
    print("\n# confirmation finished; report regenerated", flush=True)
    for n in passing:
        v, msg = evaluate_gate(n)
        print(f"  {n}: {msg}")


if __name__ == "__main__":
    main()
