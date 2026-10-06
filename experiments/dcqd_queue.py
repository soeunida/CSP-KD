"""D7/D8 queue — the two things the parallel session's E23 did not test.

E23 measured Q and C as separate predictors of harmful transitions and found
the best at AUC 0.593, then gated the D-CQD comparison, ablation and bit sweep
behind a predictor that clears it. This queue respects that gate: it runs only
the prediction experiments, and D9-D12 are deliberately absent.

The two open questions, kept separate because they fail differently:

  D7  does downstream consequence — the teacher's decision movement under a
      boundary swap, not E23's selection margin — relate to harm at all?
  D8  does multiplying it by quantization susceptibility add anything over
      consequence alone, and over the trivial `n_sent x C`?

D8 is the load-bearing one. E23 already weakened the susceptibility factor, so
if `Q x C` does not beat `C` alone the formulation is consequence-aware KD
rather than decision-critical quantization distillation, and the name has to
change with it.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.qacd_queue import Job, claim, release, run          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["imdb", "amazon", "newsgroups"]


def build_jobs(seeds):
    J = []
    # r=0.3 first: E23 and E24 both located the only regime where flips cost
    # real accuracy at a tight budget, so that is where a predictor has
    # something to find.
    for ds in DATASETS:
        for s in seeds:
            J.append(Job(f"D78__{ds}__s{s}", "run_dcqd_risk.py",
                         f"results/dcqd/{ds}__r0.3__s{s}.json",
                         ["--dataset", ds, "--ratio", "0.3", "--seed", str(s)],
                         "D7/D8: consequence, and whether Q x C beats it"))
    # the loose budget, where E23 says the flips are mostly benign — included
    # so a predictor that only works at r=0.3 is visible as such
    for ds in DATASETS:
        J.append(Job(f"D78__{ds}__r0.7", "run_dcqd_risk.py",
                     f"results/dcqd/{ds}__r0.7__s42__loose.json",
                     ["--dataset", ds, "--ratio", "0.7", "--seed", "42",
                      "--tag", "loose"],
                     "D7/D8 at a loose budget (harm should be rare)"))
    # --- D9: is the surviving quantity worth gating supervision on? --------
    # Only at W3 and a tight budget: D7/D8 measured harmful documents at 1.3%
    # of the test set at W4, and on imdb the quantized selector was more
    # accurate than the full-precision one there, so W4 has nothing to fix.
    for ds in DATASETS:
        for s_ in seeds:
            J.append(Job(f"D9__{ds}__s{s_}", "run_dcqd_train.py",
                         f"results/dcqd_train/{ds}__w3__r0.3__g0.2__s{s_}.json",
                         ["--dataset", ds, "--bits", "3", "--ratio", "0.3",
                          "--gate-frac", "0.2", "--seed", str(s_)],
                         "D9: KD allocated by consequence vs at random, "
                         "matched supervision budget"))
    # a second budget, because a gate that only works at one fraction is a
    # tuned result rather than a rule
    for ds in DATASETS:
        J.append(Job(f"D9g05__{ds}", "run_dcqd_train.py",
                     f"results/dcqd_train/{ds}__w3__r0.3__g0.5__s42.json",
                     ["--dataset", ds, "--bits", "3", "--ratio", "0.3",
                      "--gate-frac", "0.5", "--seed", "42"],
                     "D9: gate fraction 0.5"))
    return J


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--stale-hours", type=float, default=6.0)
    ap.add_argument("--worker", default="")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    jobs = build_jobs([int(s) for s in args.seeds.split(",")])
    if args.list:
        for j in jobs:
            print(f"{j.jid:20s} "
                  f"{'done' if os.path.exists(j.outfile()) else 'pending':8s} {j.note}")
        print(f"\n{len(jobs)} jobs")
        return

    gpus = [int(g) for g in args.gpus.split(",")]
    worker = args.worker or f"dcqd:{os.getpid()}"
    deadline = time.time() + args.hours * 3600
    PY = os.environ.get("CSPKD_PYTHON",
                        "/home/soeun/anaconda3/envs/pqclean/bin/python")
    gi, done, failed = 0, 0, 0
    print(f"# worker {worker} | gpus {gpus} | {len(jobs)} jobs", flush=True)
    for job in jobs:
        if time.time() > deadline:
            print("# deadline reached", flush=True); break
        if os.path.exists(job.outfile()):
            continue
        if not claim(job, worker, args.stale_hours):
            print(f"  skip {job.jid} (claimed elsewhere)", flush=True); continue
        gpu = gpus[gi % len(gpus)]; gi += 1
        t0 = time.time()
        print(f"  START {job.jid} gpu={gpu} :: {job.note}", flush=True)
        rc = run(job, gpu)
        ok = rc == 0 and os.path.exists(job.outfile())
        release(job, ok)
        done += ok; failed += (not ok)
        print(f"  {'DONE ' if ok else 'FAIL '} {job.jid} rc={rc} "
              f"({time.time() - t0:.0f}s)", flush=True)
        subprocess.run([PY, os.path.join(ROOT, "experiments", "consolidate.py")],
                       capture_output=True, cwd=ROOT)
    print(f"# finished: {done} ok, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
