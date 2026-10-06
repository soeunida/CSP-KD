"""SIKD experiment queue — S-namespace, claim-guarded, resumable.

Numbering is ``S1..S9`` and shares the claim directory with the QACD queue, so
neither this session nor the parallel one can start a job the other already
took. It does **not** reuse E1-E14 (parallel session) or Q1-Q12 (the retired
quantization-preservation programme).

The order is the argument. S1 is the gate; everything after it only means
something if S1 lands, so the sweeps come later and the confirmation seeds last.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.qacd_queue import Job, claim, main as _unused, release, run  # noqa: E402,F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["imdb", "amazon", "newsgroups"]


def _sikd(jid, ds, ratio=0.3, extra=(), tag="", note="", seed=42) -> Job:
    name = f"{ds}__r{ratio}__s{seed}" + (f"__{tag}" if tag else "")
    a = ["--dataset", ds, "--ratio", str(ratio), "--seed", str(seed)]
    a += list(extra) + (["--tag", tag] if tag else [])
    return Job(jid, "run_sikd.py", f"results/sikd/{name}.json", a, note)


def build_jobs(seeds):
    """Ordered by what the argument needs next.

    The S1 gate is answered: the SIKD consistency term adds nothing over the
    two-view control, but that control beat both the single-view baseline and
    reading the whole document. So the programme moves to decomposing *that*
    result, and the confirmation seeds run the decomposition rather than the
    superseded arm set.
    """
    DECOMP = ("unpruned,prune_kd,prune_kd_2x,resample,multiview,"
              "multiview_dup,multiview3,sikd")
    J = []

    # --- M0: how big is the run-to-run noise? ------------------------------
    # M1 re-ran S1's exact configuration and moved `unpruned` by 2.00 points on
    # imdb — an arm that never touches a subset, so the difference is training
    # nondeterminism, not sampling. Every verdict in this section used the
    # *within-run* spread across arms (0.68-1.23) as its noise floor, which is
    # 2-4x too small if that holds. These repeats measure the real floor by
    # re-running one configuration under different run indices; nothing else
    # changes, so the spread across them is pure reproduction noise.
    for ds in DATASETS:
        for rep in (1, 2, 3):
            J.append(_sikd(f"M0__{ds}__rep{rep}", ds, 0.3,
                           ["--arms", DECOMP, "--run-index", str(rep)],
                           tag=f"rep{rep}",
                           note="NOISE FLOOR: identical config, repeated"))

    # --- M1: what in `multiview` is doing the work? ------------------------
    # prune_kd_2x   same views, twice the epochs  -> is it just compute?
    # multiview_dup same subset twice per step    -> is it just the doubled batch?
    # resample      one view/step, fresh each epoch -> diversity at 1x compute
    # multiview3    three views                   -> does more help monotonically?
    for ds in DATASETS:
        J.append(_sikd(f"M1__{ds}", ds, 0.3, ["--arms", DECOMP], tag="decomp",
                       note="DECOMPOSE multiview: compute vs diversity vs simultaneity"))

    # --- M2: confirmation seeds, on the decomposition ----------------------
    for s in seeds:
        if s == 42:
            continue
        for ds in DATASETS:
            J.append(_sikd(f"M2__{ds}__s{s}", ds, 0.3, ["--arms", DECOMP],
                           tag="decomp", seed=s, note="confirmation seed"))

    # --- M3: does the effect survive other budgets? ------------------------
    for ds in DATASETS:
        for r in (0.15, 0.5):
            J.append(_sikd(f"M3__{ds}__r{r}", ds, r, ["--arms", DECOMP],
                           tag="decomp", note="budget sweep on the decomposition"))

    # --- M5: transfer off sentiment ---------------------------------------
    for ds in ("yahoo", "dbpedia"):
        J.append(_sikd(f"M5__{ds}", ds, 0.3, ["--arms", DECOMP], tag="decomp",
                       note="transfer: many-class topic"))
    return J


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="5")
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--stale-hours", type=float, default=6.0)
    ap.add_argument("--worker", default="")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    import subprocess
    import time

    jobs = build_jobs([int(s) for s in args.seeds.split(",")])
    if args.list:
        for j in jobs:
            print(f"{j.jid:22s} "
                  f"{'done' if os.path.exists(j.outfile()) else 'pending':8s} "
                  f"{j.note}")
        print(f"\n{len(jobs)} jobs")
        return

    gpus = [int(g) for g in args.gpus.split(",")]
    worker = args.worker or f"sikd:{os.getpid()}"
    deadline = time.time() + args.hours * 3600
    PY = os.environ.get("CSPKD_PYTHON",
                        "/home/soeun/anaconda3/envs/pqclean/bin/python")
    gi, done, failed = 0, 0, 0
    print(f"# worker {worker} | gpus {gpus} | {len(jobs)} jobs", flush=True)
    for job in jobs:
        if time.time() > deadline:
            print("# deadline reached", flush=True)
            break
        if os.path.exists(job.outfile()):
            continue
        if not claim(job, worker, args.stale_hours):
            print(f"  skip {job.jid} (claimed elsewhere)", flush=True)
            continue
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
