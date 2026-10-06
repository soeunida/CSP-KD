"""Persistent QACD experiment queue, safe to run alongside the other session.

The Q-numbers here are this session's QACD programme. They deliberately do
**not** reuse E1-E14, which the parallel session already assigned different
meanings to (its E9 is the quantization-selection measurement, its E11 is
encoder stability training). Two sessions numbering experiments from 1 in the
same repository is how the set-level oracle and the quantization gate each got
run twice; the mapping is written into the shared report instead.

Overlap is prevented two ways rather than by convention:

* **claims** — a worker creates ``results/claims/<job>.claim`` with ``O_EXCL``
  before starting. Whoever loses the race moves on. A claim whose pid is gone
  and whose file is older than ``--stale-hours`` is reclaimed, so a killed
  worker does not park a job forever.
* **outputs** — a job whose result JSON already exists is skipped outright,
  which also makes the queue resumable after a kill.

Jobs are ordered by what the argument depends on: the two gates first, because
if Q4 says flipped subsets cost nothing, the ablations downstream are measuring
the preservation of something free.

Usage::

    python experiments/qacd_queue.py --gpus 1,3 --hours 12
"""

from __future__ import annotations

import argparse
import errno
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CLAIMS = os.path.join(RES, "claims")
PY = os.environ.get("CSPKD_PYTHON",
                    "/home/soeun/anaconda3/envs/pqclean/bin/python")
DATASETS = ["imdb", "amazon", "newsgroups"]


@dataclass
class Job:
    jid: str
    runner: str
    out: str
    args: List[str] = field(default_factory=list)
    note: str = ""

    def outfile(self) -> str:
        return os.path.join(ROOT, self.out)


def _qacd(jid, ds, ratio, extra=(), tag="", note="", seed=42) -> Job:
    name = f"{ds}__r{ratio}__s{seed}" + (f"__{tag}" if tag else "")
    a = ["--dataset", ds, "--ratio", str(ratio), "--seed", str(seed)]
    a += list(extra) + (["--tag", tag] if tag else [])
    return Job(jid, "run_qacd.py", f"results/qacd/{name}.json", a, note)


def build_jobs(seeds: List[int]) -> List[Job]:
    J: List[Job] = []

    # --- Q4 (gate 1): does a flipped subset actually cost accuracy? ---------
    # Already answered "no" at ratio 0.5. Re-asked at budgets tight enough for
    # a wrong sentence to have somewhere to show up.
    for ds in DATASETS:
        for r in (0.25, 0.15):
            J.append(Job(f"Q4__{ds}__r{r}", "gate_quant_accuracy.py",
                         f"results/quant/accuracy/{ds}__r{r}__s42.json",
                         ["--dataset", ds, "--ratio", str(r), "--seed", "42"],
                         "gate 1: flip -> accuracy at a tight budget"))

    # --- Q5 (gate 2): is the LOO target better than the evidence score? -----
    for ds in DATASETS:
        J.append(Job(f"Q5__{ds}", "run_counterfactual_target.py",
                     f"results/cqeb/{ds}__r0.25__s42.json",
                     ["--dataset", ds, "--ratio", "0.25", "--seed", "42"],
                     "gate 2: counterfactual target vs evidence score"))

    if os.environ.get("QACD_PRESERVATION_CLOSED", "1") == "1":
        # The parallel session closed gate 1 across 27 cells: quantization
        # flips the subset and costs no accuracy, so Q7-Q12 would ablate the
        # preservation of something with no downstream value. Q4 stays: its
        # tight budgets (0.25 / 0.15) are the one regime those cells did not
        # cover, and it is cheap. Set QACD_PRESERVATION_CLOSED=0 to restore.
        return J

    # --- Q6/Q7/Q8: the method and its two ablations, one run per config -----
    # A single run trains all four arms, so fp_kd (Q6), qacd (Q7) and the
    # rank-term ablation (Q8) come out of the same job rather than three.
    for ds in DATASETS:
        for r in (0.25, 0.5):
            J.append(_qacd(f"Q7__{ds}__r{r}", ds, r,
                           note="main method + fp-only and no-rank ablations"))

    # --- Q9: progressive bit curriculum ------------------------------------
    for ds in DATASETS:
        J.append(_qacd(f"Q9__{ds}", ds, 0.25,
                       ["--bit-curriculum", "8,4,3", "--scorer-epochs", "3"],
                       tag="curric", note="INT8 -> INT4 -> INT3 during training"))

    # --- Q10: bit-width generalization -------------------------------------
    for ds in DATASETS:
        J.append(_qacd(f"Q10__{ds}", ds, 0.25, ["--bits", "8,6,4,3"],
                       tag="bits8643", note="INT8/6/4/3 evaluation sweep"))
        J.append(_qacd(f"Q10b__{ds}", ds, 0.25,
                       ["--train-bits", "3", "--bits", "8,4,3"],
                       tag="train3",
                       note="train at INT3: does the harder target transfer up?"))

    # --- Q11: encoder generalization ---------------------------------------
    for enc, tag in [("bert-base-uncased", "bert"),
                     ("roberta-base", "roberta"),
                     ("microsoft/deberta-v3-base", "deberta")]:
        for ds in DATASETS:
            J.append(_qacd(f"Q11_{tag}__{ds}", ds, 0.25, ["--encoder", enc],
                           tag=f"enc_{tag}", note=f"selection encoder = {enc}"))

    # --- Q12: does this transfer off sentiment? ----------------------------
    # QA and summarization, as originally listed, need a different task layer
    # (span extraction / ROUGE) that this repository does not have; what is
    # testable now is whether the effect survives a different *kind* of
    # classification -- 10-way topic over question+answer text, and 14-way
    # entity typing -- rather than more binary sentiment.
    for ds in ("yahoo", "dbpedia"):
        J.append(_qacd(f"Q12__{ds}", ds, 0.25,
                       note="transfer: many-class topic / entity typing"))

    # --- extra seeds for whatever the gates end up needing ------------------
    for s in seeds:
        if s == 42:
            continue
        for ds in DATASETS:
            J.append(_qacd(f"Q7__{ds}__s{s}", ds, 0.25, seed=s,
                           note="confirmation seed"))
    return J


# ---------------------------------------------------------------------------
def claim(job: Job, worker: str, stale_hours: float) -> bool:
    os.makedirs(CLAIMS, exist_ok=True)
    p = os.path.join(CLAIMS, f"{job.jid}.claim")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise
        try:
            age = (time.time() - os.path.getmtime(p)) / 3600.0
            with open(p) as f:
                owner = f.read()
            pid = int(owner.split("pid=")[1].split()[0])
            alive = os.path.exists(f"/proc/{pid}")
        except Exception:
            age, alive = stale_hours + 1, False
        if alive or age < stale_hours:
            return False
        os.remove(p)                      # dead worker; take the job back
        return claim(job, worker, stale_hours)
    with os.fdopen(fd, "w") as f:
        f.write(f"worker={worker} pid={os.getpid()} t={int(time.time())}\n")
    return True


def release(job: Job, ok: bool) -> None:
    p = os.path.join(CLAIMS, f"{job.jid}.claim")
    if ok:
        return                            # keep the claim as a done-marker
    try:
        os.remove(p)                      # failed: let someone retry it
    except OSError:
        pass


def run(job: Job, gpu: int) -> int:
    log = os.path.join(RES, "qacd_logs", f"{job.jid}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [PY, os.path.join(ROOT, "experiments", job.runner)] + job.args
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONPATH=ROOT)
    with open(log, "w") as f:
        f.write(f"# {job.jid}: {job.note}\n# {' '.join(cmd)}\n\n")
        f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                              env=env, cwd=ROOT).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="1,3")
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--stale-hours", type=float, default=6.0)
    ap.add_argument("--worker", default="")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = build_jobs(seeds)
    if args.list:
        for j in jobs:
            state = "done" if os.path.exists(j.outfile()) else "pending"
            print(f"{j.jid:28s} {state:8s} {j.runner:30s} {j.note}")
        print(f"\n{len(jobs)} jobs, "
              f"{sum(os.path.exists(j.outfile()) for j in jobs)} already done")
        return

    gpus = [int(g) for g in args.gpus.split(",")]
    worker = args.worker or f"{os.uname().nodename}:{os.getpid()}"
    deadline = time.time() + args.hours * 3600
    gi, done, failed = 0, 0, 0

    print(f"# worker {worker} | gpus {gpus} | {len(jobs)} jobs | "
          f"deadline in {args.hours}h", flush=True)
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
