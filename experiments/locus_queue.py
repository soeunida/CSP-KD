"""G1 queue — does the auxiliary term on the scorer need targeting?

Namespaced G to avoid the parallel session's E-numbers and this session's
Q/S/M/V/W/X/Y/Z/D. Claims are shared with the other queues, so neither session
can start a job the other took.
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.qacd_queue import Job, claim, release, run      # noqa: E402
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["imdb", "amazon", "newsgroups"]


def build_jobs(seeds):
    J = []
    for ds in DATASETS:
        for s in seeds:
            J.append(Job(f"G1__{ds}__s{s}", "run_locus_gate.py",
                         f"results/locusgate/{ds}__w3__r0.3__g0.2__wa50.0__s{s}.json",
                         ["--dataset", ds, "--seed", str(s)],
                         "does the scorer-side term need targeting?"))
    # A 20% gate cannot hold a pure oracle: harmful training documents are
    # ~3% of the corpus, so 84% of the slots are random padding and the arm
    # restates the control instead of bounding it. The parallel session hit
    # exactly this in its §32 and fixed it by narrowing the gate to the
    # measured prevalence. These cells do the same, so `oracle_gate` is an
    # answer key rather than mostly noise.
    for ds in DATASETS:
        for s in seeds:
            J.append(Job(f"G1pure__{ds}__s{s}", "run_locus_gate.py",
                         f"results/locusgate/{ds}__w3__r0.3__g0.03__wa50.0__s{s}__pure.json",
                         ["--dataset", ds, "--seed", str(s), "--gate-frac",
                          "0.03", "--tag", "pure"],
                         "same question with a gate narrow enough for a pure oracle"))

    # the same question at the bit-width the parallel session found most
    # reproducible, so a null is not a W3-only null
    for ds in DATASETS:
        J.append(Job(f"G1w4__{ds}", "run_locus_gate.py",
                     f"results/locusgate/{ds}__w3__r0.3__g0.2__wa50.0__s42__w4.json",
                     ["--dataset", ds, "--seed", "42", "--bits", "4",
                      "--tag", "w4"], "same, at W4"))
    return J


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="1"); ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--seeds", default="42,123,456"); ap.add_argument("--stale-hours", type=float, default=6.0)
    ap.add_argument("--worker", default=""); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    jobs = build_jobs([int(x) for x in a.seeds.split(",")])
    if a.list:
        for j in jobs:
            print(f"{j.jid:20s} {'done' if os.path.exists(j.outfile()) else 'pending':8s} {j.note}")
        print(f"\n{len(jobs)} jobs, {sum(os.path.exists(j.outfile()) for j in jobs)} done"); return
    gpus = [int(g) for g in a.gpus.split(",")]
    worker = a.worker or f"g:{os.getpid()}"
    deadline = time.time() + a.hours * 3600
    PY = os.environ.get("CSPKD_PYTHON", "/home/soeun/anaconda3/envs/pqclean/bin/python")
    gi = done = failed = 0
    print(f"# worker {worker} | gpus {gpus} | {len(jobs)} jobs", flush=True)
    for job in jobs:
        if time.time() > deadline: print("# deadline", flush=True); break
        if os.path.exists(job.outfile()): continue
        if not claim(job, worker, a.stale_hours):
            print(f"  skip {job.jid} (claimed elsewhere)", flush=True); continue
        gpu = gpus[gi % len(gpus)]; gi += 1; t0 = time.time()
        print(f"  START {job.jid} gpu={gpu}", flush=True)
        rc = run(job, gpu); ok = rc == 0 and os.path.exists(job.outfile())
        release(job, ok); done += ok; failed += (not ok)
        print(f"  {'DONE ' if ok else 'FAIL '} {job.jid} rc={rc} ({time.time()-t0:.0f}s)", flush=True)
        subprocess.run([PY, os.path.join(ROOT, "experiments", "consolidate.py")],
                       capture_output=True, cwd=ROOT)
    print(f"# finished: {done} ok, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
