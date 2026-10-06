"""Z2 — buy back the deployment gap with teacher calls instead of distillation.

Five attempts have failed to close the distance between `evidence_teacher` and
its distilled form, and each changed something inside the student: the loss
(V3), the target (V6), the head width (W2), the corpus (X1), the encoder (Y2).
This stops trying to reproduce the teacher's judgement and starts *rationing*
it.

The deployable head narrows each document to a shortlist of ``--recall-mult``
times the budget; the teacher scores only the shortlist; the budget is filled
from those scores. Two points on that curve are already known — a shortlist of
everything is `evidence_teacher`, a shortlist of nothing is
`evidence_learned` — and the question is the shape between them. If half the
gap costs a fifth of the teacher calls, the answer to "how do we deploy this"
is a schedule, not a better distillation objective.

What makes this different from the five failures is that it changes the problem
rather than the model. Nothing here has to imitate the teacher; the head only
has to keep the right sentences *in the shortlist*, which is a recall
requirement and a much weaker one than reproducing a ranking.

Reported per shortlist size:

  ``accuracy``          the student reading the resulting selection
  ``teacher_calls``     sentences actually scored by the teacher, per document
  ``recall_at_k``       fraction of the teacher's own top-budget sentences that
                        survived the head's shortlist — the mechanism, and the
                        thing that fails first if the head is bad
  ``gap_recovered``     share of the `evidence_teacher` − `evidence_learned`
                        distance closed at this shortlist size

`random` shortlists are included at each size. A cascade that matches a random
shortlist is not selecting; it is just calling the teacher on fewer sentences,
and the curve would be about teacher budget rather than about the head.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    GraphConfig, fuse, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split                        # noqa: E402
from cspkd.evidence_head import fit_rank_head                    # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402
from experiments.gate_quant_selection import (                   # noqa: E402
    centrality_scores, select_by_score, sentence_embeddings,
)

LOGGER = setup_logging()


def shortlist(scores: np.ndarray, tokens: List[int], budget: int,
              mult: float) -> List[int]:
    """The sentences the head passes to the teacher.

    Sized by token budget rather than sentence count, so `mult` means the same
    thing on a corpus of long sentences as on one of short ones.
    """
    n = len(scores)
    if mult >= 99:
        return list(range(n))
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    keep, used = [], 0
    for i in order:
        keep.append(i); used += tokens[i]
        if used >= mult * budget:
            break
    return sorted(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--mults", default="1.0,1.5,2.0,3.0,99",
                    help="shortlist size as a multiple of the token budget; "
                         "99 means the whole document, i.e. evidence_teacher")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--head-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--emb-len", type=int, default=128)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/cascade")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]
    gcfg = GraphConfig()
    mults = [float(m) for m in args.mults.split(",")]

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

    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()
    emb_tr = [sentence_embeddings(enc, etok, e.sentences, device, args.emb_len)
              for e in train]
    emb_te = [sentence_embeddings(enc, etok, e.sentences, device, args.emb_len)
              for e in test]
    enc.to("cpu"); torch.cuda.empty_cache()

    ex = lambda E, L: [(np.arange(e.shape[0]) / max(e.shape[0] - 1, 1),
                        np.asarray(l, float), centrality_scores(e, gcfg))
                       for e, l in zip(E, L)]
    ex_tr, ex_te = ex(emb_tr, sl_tr), ex(emb_te, sl_te)
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs,
                         seed=args.seed)
    LOGGER.info("head rank rho=%.3f", head.val_rho)

    def head_scores(E, X):
        out = []
        for e, x in zip(E, X):
            out.append(np.asarray(head.score(e, pos=x[0], length=x[1],
                                             centrality=x[2]), float))
        return out
    hs_tr, hs_te = head_scores(emb_tr, ex_tr), head_scores(emb_te, ex_te)

    join = lambda ex_, k: " ".join(ex_.sentences[j] for j in k)
    # the reference selections at the two ends of the curve
    ref_tr = [select_by_score(ev_tr[i], sl_tr[i], bud_tr[i]) for i in range(len(train))]
    ref_te = [select_by_score(ev_te[i], sl_te[i], bud_te[i]) for i in range(len(test))]
    rng = np.random.default_rng(args.seed)

    def cascade(i, ev, hs, L, B, mult, random_short=False):
        """Head narrows, teacher ranks within the shortlist, budget is filled."""
        n = len(hs[i])
        if random_short:
            perm = rng.permutation(n)
            sc = np.zeros(n); sc[perm] = np.arange(n)[::-1]
            short = shortlist(sc, L[i], B[i], mult)
        else:
            short = shortlist(hs[i], L[i], B[i], mult)
        masked = np.full(n, -np.inf)
        masked[short] = ev[i][short]          # teacher scores only the shortlist
        return short, select_by_score(masked, L[i], B[i])

    rows: Dict[str, dict] = {}
    y = [e.label for e in test]
    spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                     max_len=args.max_len, seed=args.seed)
    lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")

    def score_arm(name, sel_tr, sel_te, calls, note):
        model, tk, _ = train_arm(args.student, spec, train,
                                 [join(e, k) for e, k in zip(train, sel_tr)],
                                 ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                 meta["n_labels"], device, ml, lcfg)
        m = evaluate(model, tk, [join(e, k) for e, k in zip(test, sel_te)], y,
                     device, ml, args.max_len)
        m.pop("probs", None)
        rec = float(np.mean([len(set(sel_te[i]) & set(ref_te[i]))
                             / max(len(ref_te[i]), 1) for i in range(len(test))]))
        rows[name] = {**m, "teacher_calls_per_doc": calls,
                      "recall_of_teacher_selection": rec, "note": note}
        LOGGER.info("  %-16s acc=%.2f teacher calls/doc=%.1f recall=%.3f (%s)",
                    name, 100 * m["accuracy"], calls, rec, note)
        model.to("cpu"); del model; torch.cuda.empty_cache()

    # the two ends
    score_arm("evidence_learned",
              [select_by_score(hs_tr[i], sl_tr[i], bud_tr[i]) for i in range(len(train))],
              [select_by_score(hs_te[i], sl_te[i], bud_te[i]) for i in range(len(test))],
              0.0, "head only, no teacher at serving")
    score_arm("evidence_teacher", ref_tr, ref_te,
              float(np.mean([e.n_sentences for e in test])),
              "teacher scores every sentence")

    for mult in mults:
        if mult >= 99:
            continue
        for rand in (False, True):
            st_tr = [cascade(i, ev_tr, hs_tr, sl_tr, bud_tr, mult, rand)
                     for i in range(len(train))]
            st_te = [cascade(i, ev_te, hs_te, sl_te, bud_te, mult, rand)
                     for i in range(len(test))]
            calls = float(np.mean([len(s[0]) for s in st_te]))
            nm = f"cascade_x{mult}" + ("_random" if rand else "")
            score_arm(nm, [s[1] for s in st_tr], [s[1] for s in st_te], calls,
                      ("random shortlist — the control" if rand
                       else f"head shortlist at {mult}x budget"))

    lo = 100 * rows["evidence_learned"]["accuracy"]
    hi = 100 * rows["evidence_teacher"]["accuracy"]
    span = hi - lo
    for k, v in rows.items():
        v["gap_recovered_pct"] = (100.0 * (100 * v["accuracy"] - lo) / span
                                  if abs(span) > 1e-9 else None)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, args.out,
                     f"{args.dataset}__r{args.ratio}__s{args.seed}"
                     f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    save_json({"config": vars(args), "head_rho": head.val_rho,
               "gap_span": span, "arms": rows}, p)
    print(f"# wrote {p}")


if __name__ == "__main__":
    main()
