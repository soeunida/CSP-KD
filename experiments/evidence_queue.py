"""Evidence-direction experiment programme (V-namespace).

This is the only direction with something that survived the measured noise
floor (3g). Re-decided against reproduction noise, 247 contrasts left three
facts standing:

    evidence_teacher > csp (centrality)   21/21 cells, mean +4.82
    csp > random                          13/21 cells, mean +0.41
    evidence_learned ≈ evidence_teacher    1/21 cells, mean -2.55

Read together those say something sharper than "evidence selection works".
The draft's PageRank centrality rule is not distinguishable from picking
sentences at random, the signal that *is* worth something is task evidence,
and distilling it into a deployable head gives back more than half of what it
buys. The 2.55 is where a method contribution can live and be grounded in an
effect that replicates.

The programme, ordered so the claims are established before they are built on:

  V0  per-cell noise floors. 3g measured the floor at one point (ratio 0.3,
      seed 42) and applied it to cells at other ratios. Every verdict below
      needs its own floor or it inherits that approximation.
  V1  centrality vs random, head to head with repeats. A negative result about
      the draft's central mechanism deserves a direct measurement rather than
      a by-product of 21 cells at 13/21.
  V2  where the distillation gap comes from — head family and capacity.
  V3  the method: train the head on the pairs that straddle the token budget,
      since those are the only ones that can change what the classifier reads.
      `--global-pair-weight 1.0` degenerates it back to plain pairwise, which
      is the control that makes a gain attributable.
  V4  does the +4.82 hold at other budgets, or is it a ratio-0.5 artefact?
  V5  transfer: other corpora, other selection encoders.

Claims are shared with the other queues, so the parallel session cannot start
a job this one already took.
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
ALL = "none,csp,lead,random,evidence_teacher,evidence_learned"


def _ev(jid, ds, ratio, extra=(), tag="", note="", seed=42) -> Job:
    """Build a job whose expected output path matches what the runner writes.

    The runner composes the name as::

        {ds}__r{ratio}__w{weight}__{head}{_target}{_oracle}{_disN}__{tag}__s{seed}

    Every component has to be mirrored here. Missing one does not fail loudly:
    the job runs, writes its file, and the queue looks for a name that is not
    there — so it reports `rc=0` yet `FAIL`, keeps the job pending, and hands
    it to the next worker forever. That is what happened to the distractor
    cells, which re-ran for two and a half hours without the completed count
    moving.
    """
    extra = list(extra)

    def _after(flag, default=None):
        return extra[extra.index(flag) + 1] if flag in extra else default

    head = _after("--evidence-head", "ridge")
    t = _after("--evidence-target", "score")
    tgt = "" if t == "score" else "_" + t
    orc = "_oracle" if "--head-oracle" in extra else ""
    dis = ""
    nd = _after("--distractors")
    if nd and int(nd):
        mode = _after("--distractor-mode", "irrelevant")
        dis = f"_dis{int(nd)}" + {"irrelevant": "", "same_label": "c",
                                  "opposite": "o"}[mode]
    name = (f"{ds}__r{ratio}__w0.5__{head}{tgt}{orc}{dis}"
            + (f"__{tag}" if tag else "") + f"__s{seed}")
    a = ["--dataset", ds, "--ratio", str(ratio), "--seed", str(seed),
         "--methods", ALL] + extra
    a += ["--tag", tag] if tag else []
    return Job(jid, "run_evidence_selector.py", f"results/evidence/{name}.json",
               a, note)


def build_jobs(seeds):
    J = []

    # --- V0: this cell's own reproduction noise ----------------------------
    for ds in DATASETS:
        for r in (0.5, 0.7):
            for rep in (1, 2, 3):
                J.append(_ev(f"V0__{ds}__r{r}__rep{rep}", ds, r,
                             ["--run-index", str(rep)], tag=f"rep{rep}",
                             note="NOISE FLOOR at the cell the claims live in"))

    # --- V1: is the draft's centrality rule worth anything? ----------------
    # csp vs random came out 13/21 across the existing cells — a coin flip.
    # Measured directly, with seeds, because it is a claim about the paper's
    # central mechanism.
    for ds in DATASETS:
        for s in seeds:
            J.append(_ev(f"V1__{ds}__s{s}", ds, 0.5, seed=s, tag="centrality",
                         note="GATE: does PageRank centrality beat random?"))

    # --- V2: where does the distillation gap come from? --------------------
    for ds in DATASETS:
        for h in ("ridge", "rank"):
            J.append(_ev(f"V2_{h}__{ds}", ds, 0.5, ["--evidence-head", h],
                         tag=f"head_{h}", note=f"distillation gap: {h} head"))

    # --- V3: the method — budget-aware boundary ranking --------------------
    for ds in DATASETS:
        for s in seeds:
            J.append(_ev(f"V3__{ds}__s{s}", ds, 0.5,
                         ["--evidence-head", "boundary"], tag="boundary",
                         seed=s, note="METHOD: boundary-pair head"))
    # the control that makes a V3 gain attributable to the boundary weighting
    # rather than to the head family
    for ds in DATASETS:
        J.append(_ev(f"V3ctl__{ds}", ds, 0.5,
                     ["--evidence-head", "boundary", "--global-pair-weight", "1.0"],
                     tag="boundary_gw1",
                     note="CONTROL: boundary head with uniform pair weights"))

    # --- V6: reshape the target, not the objective -------------------------
    # V2's inversion — the head that fits teacher evidence better classifies
    # worse — says the target carries noise the head is spending capacity on.
    # These reduce the target's variance without touching the head, so the
    # comparison is not confounded by model family the way V3 was.
    for ds in DATASETS:
        for t in ("rank", "shrunk", "binary"):
            for s_ in seeds:
                J.append(_ev(f"V6_{t}__{ds}__s{s_}", ds, 0.5,
                             ["--evidence-target", t], tag=f"tgt_{t}", seed=s_,
                             note=f"target reshaped to {t}"))

    # --- V7: is the inversion real across a capacity ladder? ---------------
    # V2 inferred it from two points. If lower capacity really is better, a
    # ridge sweep should trace it out; if the two points were noise, it will
    # not. This also says which head to actually deploy.
    for ds in DATASETS:
        for lam in ("0.1", "10.0", "100.0"):
            J.append(_ev(f"V7_l{lam}__{ds}", ds, 0.5, ["--ridge", lam],
                         tag=f"ridge{lam}",
                         note=f"capacity ladder: ridge lambda={lam}"))

    # --- V3ctl at the method's seeds --------------------------------------
    # The boundary head was measured at three seeds and its control at one.
    # Attributing the difference to the boundary weighting off a single
    # control cell is weaker than the claim needs, whichever way it lands.
    for ds in DATASETS:
        for s_ in (123, 456):
            J.append(_ev(f"V3ctl__{ds}__s{s_}", ds, 0.5,
                         ["--evidence-head", "boundary",
                          "--global-pair-weight", "1.0"],
                         tag="boundary_gw1", seed=s_,
                         note="CONTROL at the method's other seeds"))

    # --- W1 retired ---------------------------------------------------------
    # The first version fitted the head on the test documents' own *evidence
    # scores* and called that a ceiling. It is not one: V2 established that
    # fitting the evidence target better makes downstream accuracy worse, so
    # that arm bounds target fidelity, not accuracy — and it duly came out
    # below the deployable baseline it was supposed to bound (-4.00 against
    # -0.40 on imdb seed 42). The corrected instrument fits the head to the
    # selection that maximises accuracy, and lives in run_ceiling.py.

    # --- W1b: the corrected ceiling ---------------------------------------
    for ds in DATASETS:
        for s_ in seeds:
            J.append(Job(f"W1b__{ds}__s{s_}", "run_ceiling.py",
                         f"results/ceiling/{ds}__r0.5__s{s_}.json",
                         ["--dataset", ds, "--ratio", "0.5", "--seed", str(s_)],
                         "CEILING: representation cost vs target cost"))

    # --- W2: the capacity axis that actually moves -------------------------
    # V7 swept ridge lambda across three orders of magnitude and moved the
    # head fit by 0.004. That was a broken instrument, not a null result, so
    # the inversion V6 was built on is still untested. Hidden width moves it.
    for ds in DATASETS:
        for h in ("8", "256", "1024"):
            J.append(_ev(f"W2_h{h}__{ds}", ds, 0.5,
                         ["--evidence-head", "rank", "--head-hidden", h],
                         tag=f"hid{h}", note=f"capacity ladder: hidden={h}"))

    # --- X1: does anything win where selection actually decides? -----------
    # The scope condition every failure in this session shares. On these
    # corpora reading half the document costs nothing, random matches
    # PageRank, and a label-free oracle sits +0.63 above teacher evidence — so
    # a selection method has no room to show an advantage. Padding each
    # document with sentences from documents of a *different* label removes
    # that excuse: the budget is unchanged, so a selector that misses the
    # original sentences reads mostly irrelevant text.
    #
    # `dis*c` is the control: padding drawn from the *same* label, so the
    # document is equally long but the padding is not misleading. Without it a
    # gain here would not separate "selection got harder" from "the input got
    # longer".
    # the control runs first: it decides what a sign flip in the distractor
    # cells means, and scheduling it last would leave 18 cells uninterpretable
    # until the very end
    for ds in DATASETS:
        J.append(_ev(f"X1ctl_d20__{ds}", ds, 0.5,
                     ["--distractors", "20", "--distractor-mode", "same_label"],
                     tag="dis20c",
                     note="CONTROL: +20 same-label sentences (length, not difficulty)"))
    for ds in DATASETS:
        for nd in (10, 20):
            for s_ in seeds:
                J.append(_ev(f"X1_d{nd}__{ds}__s{s_}", ds, 0.5,
                             ["--distractors", str(nd)], tag=f"dis{nd}",
                             seed=s_,
                             note=f"scope: +{nd} misleading sentences/document"))

    # --- Y2: close the deployment gap by moving the encoder, not the head --
    # The gap between the teacher-scored selector and its distilled form is
    # the one result that did not turn under X1: -2.50 on the natural corpora
    # and -1.14 with distractors. Four attempts to close it changed the loss,
    # the target or the head width, all on top of a frozen encoder, and W1b
    # put the representation cost (+8.78) above the target cost (-4.35). This
    # trains the encoder on the evidence target instead.
    for ds in DATASETS:
        for s_ in seeds:
            J.append(_ev(f"Y2__{ds}__s{s_}", ds, 0.5,
                         ["--evidence-head", "finetune"], tag="ft", seed=s_,
                         note="deployment gap: fine-tune the encoder"))
    # and in the regime where selection decides, since the gap is real there too
    for ds in DATASETS:
        J.append(_ev(f"Y2dis__{ds}", ds, 0.5,
                     ["--evidence-head", "finetune", "--distractors", "20"],
                     tag="ft", note="deployment gap under distractors"))

    # --- Z1: is the deployment gap a real cost, or an assumption? ----------
    # Five interventions have tried to close the gap between the teacher-scored
    # selector and its distilled form, all on the premise that the teacher
    # cannot be called at serving. That premise has never been measured. If
    # scoring sentences with the teacher costs less than pruning saves, there
    # is no gap to close.
    for ds in DATASETS:
        J.append(Job(f"Z1__{ds}", "run_teacher_cost.py",
                     f"results/cost/{ds}__r0.5__s42.json",
                     ["--dataset", ds, "--ratio", "0.5", "--seed", "42"],
                     "COST: teacher scoring against what pruning saves"))

    # --- Z1b: where does pruning start to pay for its own selector? --------
    # The headline cost measurement found pruning saving 0.010 ms per document
    # at 286 tokens, against 11.5 ms for the cheapest selector. That is a fact
    # about short inputs on an idle GPU, not about pruning: attention is
    # quadratic in sequence length, so the saving has to appear somewhere.
    for ds in DATASETS:
        J.append(Job(f"Zsweep__{ds}", "run_teacher_cost.py",
                     f"results/cost/{ds}__r0.5__s42__sweep.json",
                     ["--dataset", ds, "--ratio", "0.5", "--seed", "42",
                      "--lengths", "64,128,256,384,512",
                      "--sweep-bs", "8,32", "--tag", "sweep"],
                     "COST: where pruning starts to pay for its selector"))

    # --- Z2: ration the teacher instead of imitating it --------------------
    for ds in DATASETS:
        J.append(Job(f"Z2__{ds}", "run_cascade.py",
                     f"results/cascade/{ds}__r0.5__s42.json",
                     ["--dataset", ds, "--ratio", "0.5", "--seed", "42"],
                     "CASCADE: head shortlists, teacher ranks the shortlist"))

    # --- Z3: a selector small enough to pay for itself ---------------------
    # Token billing gives a break-even that does not depend on document
    # length: the selector has to read every sentence to rank them, so pruning
    # at ratio r saves r*N student-tokens and spends N selector-tokens, and it
    # pays only when price(selector)/price(student) < r. At r = 0.5 with a
    # 66.4M student that is a ceiling of ~33M parameters — which the 66.4M
    # DistilBERT encoder used everywhere above cannot meet, and the two
    # teachers miss by a factor of eight.
    #
    # These three sit under the ceiling. The question is whether the evidence
    # signal survives the smaller encoder: W2 found head width barely moved
    # the fit at all, which leaves room for it to survive.
    for enc, tag, mp in [("google/bert_uncased_L-4_H-512_A-8", "enc_l4h512", 28.8),
                         ("sentence-transformers/all-MiniLM-L6-v2", "enc_minilm", 22.7),
                         ("google/bert_uncased_L-2_H-128_A-2", "enc_tiny", 4.4)]:
        for ds in DATASETS:
            J.append(_ev(f"Z3_{tag}__{ds}", ds, 0.5, ["--encoder", enc],
                         tag=tag,
                         note=f"selector {mp:.1f}M params — under the 33M "
                              f"break-even"))

    # --- Z4: the one configuration where all three conditions can hold -----
    # Three conditions were isolated separately and never combined:
    #   accuracy  selection only changes the answer when the document contains
    #             irrelevant text (3m)
    #   latency   pruning never covers its selector at any length the student
    #             can encode (3o) — so this axis is abandoned, not satisfied
    #   tokens    the selector has to be under ~34M parameters against a 66.4M
    #             student (3o), and 4.4M matched 66.4M on accuracy (3p)
    # Distractors supply the first, a small encoder the third. Nothing has been
    # run with both at once, and it is the only combination left in which
    # sentence pruning is defensible on its own terms.
    for enc, tag in [("google/bert_uncased_L-2_H-128_A-2", "tiny_dis"),
                     ("sentence-transformers/all-MiniLM-L6-v2", "minilm_dis")]:
        for ds in DATASETS:
            for s_ in seeds:
                J.append(_ev(f"Z4_{tag}__{ds}__s{s_}", ds, 0.5,
                             ["--encoder", enc, "--distractors", "20"],
                             tag=tag, seed=s_,
                             note="small selector under distractors — the only "
                                  "configuration where accuracy and token cost "
                                  "can both hold"))
    # the same-label control, at the front so the verdict is interpretable
    for enc, tag in [("google/bert_uncased_L-2_H-128_A-2", "tiny_disc")]:
        for ds in DATASETS:
            J.append(_ev(f"Z4ctl_{tag}__{ds}", ds, 0.5,
                         ["--encoder", enc, "--distractors", "20",
                          "--distractor-mode", "same_label"],
                         tag=tag,
                         note="CONTROL: same-label padding, small selector"))

    # --- V4: does the effect hold at other budgets? ------------------------
    for ds in DATASETS:
        for r in (0.15, 0.3):
            J.append(_ev(f"V4__{ds}__r{r}", ds, r, tag="budget",
                         note="budget sweep on the surviving effect"))

    # --- V5: transfer ------------------------------------------------------
    for ds in ("yahoo", "dbpedia"):
        J.append(_ev(f"V5__{ds}", ds, 0.5, tag="transfer",
                     note="transfer: many-class topic / entity typing"))
    for enc, tag in [("bert-base-uncased", "bert"), ("roberta-base", "roberta")]:
        J.append(_ev(f"V5_{tag}__imdb", "imdb", 0.5, ["--encoder", enc],
                     tag=f"enc_{tag}", note=f"selection encoder = {enc}"))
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

    jobs = build_jobs([int(s) for s in args.seeds.split(",")])
    if args.list:
        for j in jobs:
            print(f"{j.jid:26s} "
                  f"{'done' if os.path.exists(j.outfile()) else 'pending':8s} "
                  f"{j.note}")
        print(f"\n{len(jobs)} jobs, "
              f"{sum(os.path.exists(j.outfile()) for j in jobs)} done")
        return

    gpus = [int(g) for g in args.gpus.split(",")]
    worker = args.worker or f"ev:{os.getpid()}"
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
