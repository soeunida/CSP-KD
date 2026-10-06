"""W1b — how much of the deployment gap is the representation, and how much is
the target?

Four attempts to close the gap between the teacher-scored selector and its
distilled form failed, all by changing the training procedure. Before a fifth,
the problem needs bounding, and the first attempt at bounding it was wrong:
it fitted the head on the test documents' own *evidence scores* and called that
a ceiling. V2 had already shown why that does not work — a head that reproduces
the evidence target more faithfully classifies **worse** — so fitting the target
harder bounds target fidelity, not accuracy. It duly came out below the
deployable baseline it was meant to bound (-4.00 against -0.40 on imdb seed 42),
which is how the error was caught.

The quantity that actually bounds accuracy is the selection that *maximises*
accuracy. This measures three levels, and the gaps between them say where the
loss is:

  ``oracle_select``   for each document, search admissible subsets at the token
                      budget and keep the one the student gets right. Not a
                      head at all — the best any selector could do here.
  ``head_on_oracle``  a head fitted to reproduce those oracle subsets, from the
                      frozen embeddings. The ceiling for a head over these
                      features.
  ``head_on_evidence``the deployable arm: the same head family fitted to teacher
                      evidence, as every previous attempt used.

    oracle_select − head_on_oracle   -> what the **representation** costs
    head_on_oracle − head_on_evidence -> what the **target** costs

If the first gap dominates, no training procedure over frozen embeddings will
close anything and the next move is to fine-tune the encoder. If the second
dominates, the evidence score is the wrong target and a better one exists —
which is testable, because `oracle_select` is one.

The oracle uses test labels and is not deployable; it is a bound, and is
labelled as such wherever it appears.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    GraphConfig, fuse, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split, stratified_head                        # noqa: E402
from cspkd.evidence_head import fit_rank_head                    # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.sikd import gumbel_topk_subset                        # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402
from experiments.gate_quant_selection import (                   # noqa: E402
    centrality_scores, select_by_score, sentence_embeddings,
)

LOGGER = setup_logging()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--candidates", type=int, default=24,
                    help="subsets searched per document for the oracle")
    ap.add_argument("--head-epochs", type=int, default=20)
    ap.add_argument("--head-hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--emb-len", type=int, default=128)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/ceiling")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if args.limit:
        train = stratified_head(train, args.limit, args.seed)
        test = stratified_head(test, max(args.limit // 2, 8), args.seed)
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]
    gcfg = GraphConfig()

    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    else:
        pool = train
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"],
                                       device, ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=args.seed,
                                       with_sentence_logits=True)
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, ml,
                                 epochs=args.teacher_epochs,
                                 max_len=args.max_len, seed=args.seed,
                                 models=handles, with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    ens_tr = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ens_te = fuse(torch.from_numpy(cte.logits).float(), tau=1.0, multilabel=ml)

    def evidence_of(cache, examples, ens):
        out = []
        for i in range(len(examples)):
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, cache.sent_logits[i], axes=(0, 0))
            out.append(sentence_evidence(fused, ens.probs[i].numpy(), multilabel=ml))
        return out
    ev_tr = evidence_of(ctr, train, ens_tr)
    ev_te = evidence_of(cte, test, ens_te)
    LOGGER.info("teachers ready")

    from transformers import AutoModel, AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    sl = lambda exs: [[len(stok(s)["input_ids"]) for s in e.sentences] for e in exs]
    sl_tr, sl_te = sl(train), sl(test)
    bud = lambda L: [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
                     for l in L]
    bud_tr, bud_te = bud(sl_tr), bud(sl_te)

    base = AutoModel.from_pretrained(args.encoder).to(device).eval()
    emb_tr = [sentence_embeddings(base, etok, e.sentences, device, args.emb_len)
              for e in train]
    emb_te = [sentence_embeddings(base, etok, e.sentences, device, args.emb_len)
              for e in test]
    base.to("cpu"); torch.cuda.empty_cache()

    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    extras = lambda E, L: [(np.arange(e.shape[0]) / max(e.shape[0] - 1, 1),
                            np.asarray(l, float), centrality_scores(e, gcfg))
                           for e, l in zip(E, L)]

    # a reference student, trained on the teacher-scored selection, against
    # which the oracle search is run
    ev_sel_tr = [select_by_score(ev_tr[i], sl_tr[i], bud_tr[i])
                 for i in range(len(train))]
    spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                     max_len=args.max_len, seed=args.seed)
    lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")
    student, stk, _ = train_arm(args.student, spec, train,
                                [join(e, k) for e, k in zip(train, ev_sel_tr)],
                                ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                meta["n_labels"], device, ml, lcfg)
    student.eval()

    @torch.no_grad()
    def agree_prob(texts, anchor, bs=32):
        """Agreement with the teacher's full-document distribution.

        The label-free objective. Selecting by the gold label — as
        ``correct_prob`` does — produces a bound no feature could reach, because
        part of the oracle's advantage is information about the answer rather
        than about the document. This one is a ceiling a deployable selector
        could actually chase, so it is the one the decomposition uses.
        """
        out = []
        for i in range(0, len(texts), bs):
            enc = stk(list(texts[i:i + bs]), padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt").to(device)
            p = F.softmax(student(**enc).logits.float(), -1).cpu().numpy()
            q = np.asarray(anchor[i:i + bs])
            m = 0.5 * (p + q)
            kl = lambda a2, b2: (a2 * (np.log(a2 + 1e-8) - np.log(b2 + 1e-8))).sum(-1)
            out.append(-(0.5 * kl(p, m) + 0.5 * kl(q, m)))   # higher = closer
        return np.concatenate(out)

    @torch.no_grad()
    def correct_prob(texts, labels, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = stk(list(texts[i:i + bs]), padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt").to(device)
            p = F.softmax(student(**enc).logits.float(), -1).cpu().numpy()
            out.append(p[np.arange(len(p)), np.asarray(labels[i:i + bs])])
        return np.concatenate(out)

    stats: Dict[str, dict] = {}

    def oracle_subsets(examples, E, L, B, ev, tag, objective="label",
                       anchor=None):
        """Search admissible subsets and keep the one scoring best.

        ``objective="label"`` maximises the gold-class probability — a bound,
        but a loose one, since part of what it exploits is the answer itself.
        ``objective="teacher"`` maximises agreement with the teacher's
        full-document prediction and uses no label at all.
        """
        rng = np.random.default_rng(args.seed)
        score = ((lambda txt: correct_prob(txt, [e.label for e in examples]))
                 if objective == "label"
                 else (lambda txt: agree_prob(txt, anchor)))
        best = [select_by_score(ev[i], L[i], B[i]) for i in range(len(examples))]
        best_p = score([join(e, k) for e, k in zip(examples, best)])
        start_p = best_p.copy()
        t0 = time.time()
        for c in range(args.candidates):
            cand = [gumbel_topk_subset(ev[i], L[i], B[i], rng, temp=1.0)
                    for i in range(len(examples))]
            p = score([join(e, k) for e, k in zip(examples, cand)])
            better = p > best_p
            for i in np.flatnonzero(better):
                best[i] = cand[i]
            best_p = np.maximum(best_p, p)
        # counting improvements is not enough: a degenerate student whose
        # output barely depends on the input "improves" on most documents by
        # ~1e-8, which is how the first version of this guard passed on a
        # model sitting at chance. The magnitude is what makes the bound tight.
        delta = best_p - start_p
        moved = int((delta > 1e-3).sum())
        gained = float(delta.mean())
        median_gain = float(np.median(delta))
        spread = float(best_p.std())
        LOGGER.info("  oracle search (%s): %d candidates x %d docs in %.0fs | "
                    "improved %d/%d by >1e-3, mean %+.4f median %+.4f, "
                    "correct-class prob sd %.4f", tag, args.candidates,
                    len(examples), time.time() - t0, moved, len(examples),
                    gained, median_gain, spread)
        # If the search improves nothing, the student is insensitive to which
        # subset it reads and the oracle is not an upper bound on anything —
        # the three levels would collapse onto each other and read as "no
        # headroom" when the instrument simply had no signal to work with.
        vacuous = moved == 0 or gained < 1e-4 or spread < 1e-3
        if vacuous:
            LOGGER.warning("  oracle search (%s) is VACUOUS (moved=%d, mean "
                           "gain %+.6f, prob sd %.6f): the student barely "
                           "responds to which subset it reads, so the three "
                           "levels collapse for want of signal rather than "
                           "for want of headroom", tag, moved, gained, spread)
        stats[tag] = {"improved_documents": moved, "n": len(examples),
                      "mean_prob_gain": gained, "median_prob_gain": median_gain,
                      "correct_prob_sd": spread, "vacuous": bool(vacuous)}
        return best

    LOGGER.info("searching oracles")
    orc_tr = oracle_subsets(train, emb_tr, sl_tr, bud_tr, ev_tr, "train")
    orc_te = oracle_subsets(test, emb_te, sl_te, bud_te, ev_te, "test")
    # the label-free bound, which is the one a deployable selector could chase
    tf_tr = oracle_subsets(train, emb_tr, sl_tr, bud_tr, ev_tr, "train_tf",
                           objective="teacher", anchor=ens_tr.probs.numpy())
    tf_te = oracle_subsets(test, emb_te, sl_te, bud_te, ev_te, "test_tf",
                           objective="teacher", anchor=ens_te.probs.numpy())

    # binary targets: was this sentence in the accuracy-oracle subset?
    to_binary = lambda sets, E: [np.array([1.0 if j in set(s) else 0.0
                                           for j in range(e.shape[0])])
                                 for s, e in zip(sets, E)]

    heads = {
        "head_on_oracle": (to_binary(orc_tr, emb_tr), "fitted to the "
                           "label-oracle selection (loose bound)"),
        "head_on_teacher_oracle": (to_binary(tf_tr, emb_tr), "fitted to the "
                                   "label-free oracle — the one a deployable "
                                   "selector could chase"),
        "head_on_evidence": (ev_tr, "fitted to teacher evidence — the "
                             "deployable arm every attempt has used"),
    }
    ex_tr, ex_te = extras(emb_tr, sl_tr), extras(emb_te, sl_te)
    y = [e.label for e in test]
    tok_full = float(np.mean([len(stok(e.text)["input_ids"]) for e in test]))
    rows: Dict[str, dict] = {}

    def score_arm(name, sel_te, note, head_rho=None):
        txt = [join(e, k) for e, k in zip(test, sel_te)]
        m = evaluate(student, stk, txt, y, device, ml, args.max_len)
        m.pop("probs", None)
        tp = float(np.mean([len(stok(t)["input_ids"]) for t in txt]))
        rows[name] = {**m, "tokens": tp,
                      "token_retention_pct": 100.0 * tp / max(tok_full, 1e-9),
                      "head_rho": head_rho, "note": note}
        LOGGER.info("  %-18s acc=%.2f tok=%.1f%%  (%s)", name,
                    100 * m["accuracy"], rows[name]["token_retention_pct"], note)

    score_arm("unpruned", [list(range(len(e.sentences))) for e in test],
              "reads everything")
    score_arm("evidence_teacher",
              [select_by_score(ev_te[i], sl_te[i], bud_te[i])
               for i in range(len(test))],
              "teacher-scored selection, not deployable at serving")
    score_arm("oracle_select", orc_te,
              "LOOSE BOUND: best subset per document, chosen using the label")
    score_arm("oracle_teacher", tf_te,
              "BOUND: best subset per document by agreement with the teacher — "
              "no label used")
    for name, (target, note) in heads.items():
        h = fit_rank_head(emb_tr, target, ex_tr, epochs=args.head_epochs,
                          seed=args.seed, hidden=args.head_hidden)
        sel = []
        for i in range(len(test)):
            n = emb_te[i].shape[0]
            s = h.score(emb_te[i], pos=ex_te[i][0], length=ex_te[i][1],
                        centrality=ex_te[i][2])
            sel.append(select_by_score(np.asarray(s, float), sl_te[i], bud_te[i]))
        score_arm(name, sel, note, head_rho=h.val_rho)

    a = lambda k: 100 * rows[k]["accuracy"]
    # the decomposition uses the label-free bound. The label oracle is kept
    # alongside it, but part of its advantage is information about the answer
    # that no feature could encode, so a gap measured against it overstates
    # what the representation costs.
    decomp = {
        "representation_cost": a("oracle_teacher") - a("head_on_teacher_oracle"),
        "target_cost": a("head_on_teacher_oracle") - a("head_on_evidence"),
        "total_gap": a("oracle_teacher") - a("head_on_evidence"),
        "label_oracle_cost": a("oracle_select") - a("head_on_oracle"),
        "label_free_headroom": a("oracle_teacher") - a("evidence_teacher"),
    }
    LOGGER.info("representation costs %+.2f, target costs %+.2f, total %+.2f",
                decomp["representation_cost"], decomp["target_cost"],
                decomp["total_gap"])

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}"
                       f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # ordering check: the bound must dominate the head fitted to it, which must
    # dominate the head fitted to the evidence score. A violation means the
    # instrument is measuring something other than what it claims — which is
    # how the first version of this experiment was caught.
    # Only the oracles are bounds. `head_on_oracle` beating `head_on_evidence`
    # was never guaranteed — they are different targets, and one can simply be
    # harder to learn — so requiring it was an error in the first version of
    # this check, not a fault in the runs it flagged.
    ordered = all(a("oracle_select") >= a(k) - 1e-9
                  for k in rows if k != "oracle_select")
    vac = any(v.get("vacuous") for v in stats.values())
    save_json({"config": vars(args), "arms": rows, "decomposition": decomp,
               "oracle_search": stats, "ordering_holds": bool(ordered),
               "vacuous": bool(vac)}, out)
    if vac:
        LOGGER.warning("this cell is not interpretable: the oracle search had "
                       "no signal to work with")
    if not ordered:
        LOGGER.warning("ordering violated (oracle %.2f, head_on_oracle %.2f, "
                       "head_on_evidence %.2f) — treat this cell as a "
                       "measurement fault, not a result", a("oracle_select"),
                       a("head_on_oracle"), a("head_on_evidence"))
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
