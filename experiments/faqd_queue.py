"""FAQD experiment queue (F-namespace), gated on F3.

FAQD's premise is that quantization-induced selection flips are harmful and
worth preventing by widening the boundary margin on the documents where the
predicted shift exceeds it. Two independent measurements in this repository
already argue against that: Gate 1 closed across 27 cells (quantized selection
keeps as little as 16% of the FP subset with no accuracy change), and the
parallel session's stability training and margin-adaptive budgets both failed
to beat doing nothing.

The one surviving route is that the cost is concentrated in the fragile
documents and averaged away over the robust ones. That is F3, and this queue
is built so the training programme does not run unless F3 says yes:

    F1  is the first-order sensitivity estimate faithful, and does it beat
        trivial proxies?                          -> validates STEP 1
    F2  what fraction of documents are fragile?   -> validates the sparsity claim
    F3  do fragile documents lose more accuracy than robust ones under
        quantized selection?                      -> validates the premise
    ----------------------------- gate ------------------------------------
    F4  FAQD training vs standard KD at the target bit-width
    F5  selective (fragile-only) vs uniform margin intervention
    F6  computed sigma_b(D) vs a fixed constant   -> is STEP 1 worth its cost?
    F7  FAQD vs standard QAT at W4
    F8  bit-width curriculum with the fragile set recomputed each stage

Running F4-F8 before F3 lands would spend GPU on widening margins that may
protect nothing, which is the specific failure the last three directions in
this project shared. ``--force-training`` overrides the gate if you want the
arms measured regardless.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.qacd_queue import Job, claim, release, run          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DATASETS = ["imdb", "amazon", "newsgroups"]


def _gates(jid, ds, ratio, extra=(), tag="", note="", seed=42) -> Job:
    name = f"{ds}__r{ratio}__s{seed}" + (f"__{tag}" if tag else "")
    a = ["--dataset", ds, "--ratio", str(ratio), "--seed", str(seed)] + list(extra)
    a += ["--tag", tag] if tag else []
    return Job(jid, "run_faqd_gates.py", f"results/faqd/{name}.json", a, note)


def build_gate_jobs(seeds):
    J = []
    # F1-F3 all come out of one run: the sensitivity pass, the fragility split
    # and the student are shared, so measuring them separately would repeat the
    # expensive parts three times.
    for ds in DATASETS:
        for s in seeds:
            J.append(_gates(f"F123__{ds}__s{s}", ds, 0.3, seed=s,
                            note="GATES F1/F2/F3: fidelity, selectivity, harm"))
    # the ratio the earlier quantization gates used, so F3 can be compared
    # against Gate 1 on its own budget
    for ds in DATASETS:
        J.append(_gates(f"F123__{ds}__r0.5", ds, 0.5, tag="r05",
                        note="F1/F2/F3 at the budget Gate 1 used"))
    return J


def f3_verdict():
    """Did fragility predict harm? Returns (decided, passed, message)."""
    rows = []
    for p in glob.glob(os.path.join(RES, "faqd", "*.json")):
        if "smoke" in p:
            continue
        with open(p) as f:
            d = json.load(f)
        for bits, r in d.get("F3_fragility_predicts_harm", {}).items():
            if r.get("fragile_minus_robust") is not None:
                rows.append((d["config"]["dataset"], bits,
                             r["fragile_minus_robust"], r["overall_delta"]))
    if len(rows) < 3:
        return False, False, f"only {len(rows)} F3 cells so far"
    neg = [r for r in rows if r[2] < 0]          # fragile lost more than robust
    msg = (f"{len(neg)}/{len(rows)} cells have fragile documents losing more "
           f"than robust ones; mean gap "
           f"{sum(r[2] for r in rows) / len(rows):+.2f} points")
    # the premise needs fragility to concentrate the harm in a clear majority
    return True, len(neg) >= 0.7 * len(rows), msg


def build_training_jobs(seeds):
    """F4-F8. Only built once F3 has passed."""
    J = []
    for ds in DATASETS:
        J.append(Job(f"F4__{ds}", "run_faqd.py", f"results/faqd_train/{ds}__s42.json",
                     ["--dataset", ds, "--seed", "42"],
                     "F4/F5/F6: FAQD vs KD, selective vs uniform, "
                     "estimated vs fixed sigma"))
    for ds in DATASETS:
        J.append(Job(f"F7__{ds}", "run_faqd.py",
                     f"results/faqd_train/{ds}__s42__qat.json",
                     ["--dataset", ds, "--seed", "42", "--arms", "qat,faqd",
                      "--tag", "qat"], "F7: FAQD vs standard QAT at W4"))
        J.append(Job(f"F8__{ds}", "run_faqd.py",
                     f"results/faqd_train/{ds}__s42__curric.json",
                     ["--dataset", ds, "--seed", "42", "--arms", "faqd,faqd_curric",
                      "--tag", "curric"],
                     "F8: bit curriculum with the fragile set recomputed"))
    return J


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="6")
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--stale-hours", type=float, default=6.0)
    ap.add_argument("--worker", default="")
    ap.add_argument("--force-training", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = build_gate_jobs(seeds)
    if args.list:
        for j in jobs:
            print(f"{j.jid:22s} "
                  f"{'done' if os.path.exists(j.outfile()) else 'pending':8s} "
                  f"{j.note}")
        decided, passed, msg = f3_verdict()
        print(f"\nF3 gate: {'PASS' if passed else 'not passed'} "
              f"({'decided' if decided else 'undecided'}) — {msg}")
        print(f"{len(jobs)} gate jobs; "
              f"{len(build_training_jobs(seeds))} training jobs behind the gate")
        return

    gpus = [int(g) for g in args.gpus.split(",")]
    worker = args.worker or f"faqd:{os.getpid()}"
    deadline = time.time() + args.hours * 3600
    PY = os.environ.get("CSPKD_PYTHON",
                        "/home/soeun/anaconda3/envs/pqclean/bin/python")
    gi, done, failed = 0, 0, 0
    print(f"# worker {worker} | gpus {gpus} | {len(jobs)} gate jobs", flush=True)

    def drain(job_list):
        nonlocal gi, done, failed
        for job in job_list:
            if time.time() > deadline:
                print("# deadline reached", flush=True)
                return False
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
            subprocess.run([PY, os.path.join(ROOT, "experiments",
                                             "consolidate.py")],
                           capture_output=True, cwd=ROOT)
        return True

    if not drain(jobs):
        return

    decided, passed, msg = f3_verdict()
    print(f"\n# F3 gate: {msg}", flush=True)
    if not passed and not args.force_training:
        print("# F3 did not pass — the fragile documents are not where the "
              "accuracy goes, so a margin-widening loss would be protecting "
              "something with no measured cost. F4-F8 not launched. Re-run "
              "with --force-training to measure them anyway.", flush=True)
        return
    runner = os.path.join(ROOT, "experiments", "run_faqd.py")
    if not os.path.exists(runner):
        print("# F3 passed, but experiments/run_faqd.py is not written yet. "
              "It was left until the gate decided, so that the training "
              "programme is built against a premise that survived rather than "
              "one assumed. Write it, then re-run this queue.", flush=True)
        return
    print("# F3 passed — launching the training programme", flush=True)
    drain(build_training_jobs(seeds))
    print(f"# finished: {done} ok, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
