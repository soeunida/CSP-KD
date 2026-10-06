"""D7/D8 — does expected decision risk find the flips that actually hurt?

The parallel session's E23 established the label and the baselines: a flip is
**harmful** when the student reads the quantized subset and gets a document
wrong that the full-precision subset got right; 11-16% of flips are harmful;
and the best predictor of them is sampled susceptibility at AUC 0.593, against
0.504 for a sentence-count baseline. Gradient susceptibility was at chance
(0.482). On that basis E23 gated the D-CQD comparison, its ablation and the
bit-width sweep, and this script does not run any of them.

What E23 did **not** test is the actual D-CQD claim. It measured Q and C as
separate predictors; D-CQD is about their product — that `R = Q x C` separates
harmful flips where neither factor alone does. There is no product column in
that table. And its `C_margin` is a *selection* margin, the score gap at the
budget boundary; the consequence D-CQD means is *downstream*, how far the
classifier's answer moves when the subset changes at all. This measures both,
so the two readings of C stay distinguishable.

Predictors, all computable before quantizing:

  ``Q_grad``      first-order predicted score movement (E23: at chance)
  ``Q_sampled``   fraction of stochastic-rounding draws that change the subset
  ``C_margin``    selection margin at the budget boundary — E23's C
  ``C_conf``      the student's own confidence on the FP subset
  ``C_swap``      mean JS between p(y|S_fp) and p(y|S_alt) over sampled
                  alternative subsets — how much the answer moves if the subset
                  moves at all, which is the downstream reading of consequence
  ``teacher_ent`` teacher ensemble entropy
  ``n_sent``      the trivial baseline E23 used
  ``QxC_*``       the products, plus ``Q+C`` and ``Q x max(C)`` for D8
  ``R_sampled``   fraction of sampled draws whose subset change actually flips
                  the student's prediction — the exact quantity the product is
                  a cheap stand-in for, and the D8 reference

Reported as AUROC against the harmful-transition label, with the cost of each
estimator in forward passes so D8's accuracy-vs-cost trade is measured rather
than asserted.

The draft quotes 0.84 for `Q x C` and 0.86 for sampled risk. Those are targets,
not measurements from this repository; 0.593 is the only measured value either
session has.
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
from cspkd.faqd import (                                         # noqa: E402
    boundary_margin, jvp_sensitivity, quant_delta,
)
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.qacd import SentenceScorer, collate_documents, score_batch  # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, train_arm                   # noqa: E402
from experiments.run_counterfactual_target import (              # noqa: E402
    teacher_probs_for_texts,
)
from experiments.gate_quant_selection import select_by_score     # noqa: E402
from experiments.run_faqd_gates import train_scorer              # noqa: E402

LOGGER = setup_logging()


def vec(v) -> np.ndarray:
    """One score per document.

    Some of these come back per-teacher rather than per-document — the fused
    ensemble reports an entropy column per teacher — and silently indexing a
    2-D array with a 1-D mask is the kind of shape bug that reads as a crash
    here and as a wrong number somewhere quieter.
    """
    v = np.asarray(v, float)
    return v if v.ndim == 1 else v.reshape(v.shape[0], -1).mean(-1)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUROC; nan when one class is absent."""
    y = np.asarray(y, bool)
    s = vec(s)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks over ties, or ties inflate the score
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    npos, nneg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auprc(y, s) -> float:
    """Average precision. Reported alongside AUROC because harmful documents
    are 4-10% of the test set, and AUROC flatters a predictor at that skew."""
    y, s = np.asarray(y, bool), vec(s)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s)
    hits = y[order].cumsum()
    prec = hits / np.arange(1, len(y) + 1)
    return float((prec * y[order]).sum() / y.sum())


def topk_precision(y, s, frac: float) -> float:
    y, s = np.asarray(y, bool), vec(s)
    k = max(1, int(frac * len(y)))
    idx = np.argsort(-np.nan_to_num(s, nan=-np.inf))[:k]
    return float(y[idx].mean())


def topk_recall(y, s, frac: float) -> float:
    y, s = np.asarray(y, bool), vec(s)
    if y.sum() == 0:
        return float("nan")
    k = max(1, int(frac * len(y)))
    idx = np.argsort(-np.nan_to_num(s, nan=-np.inf))[:k]
    return float(y[idx].sum() / y.sum())


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = vec(a), vec(b)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", default="4,3")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--scorer-epochs", type=int, default=3)
    ap.add_argument("--scorer-lr", type=float, default=2e-5)
    ap.add_argument("--scorer-bs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--sent-len", type=int, default=64)
    ap.add_argument("--max-sent", type=int, default=16)
    ap.add_argument("--draws", type=int, default=8,
                    help="stochastic-rounding draws for Q_sampled / R_sampled")
    ap.add_argument("--alts", type=int, default=6,
                    help="alternative subsets sampled for C_swap")
    ap.add_argument("--swaps", type=int, default=3,
                    help="D7: boundary sentences swapped in and out for C(D)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/dcqd")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if args.limit:
        train = stratified_head(train, args.limit, args.seed)
        test = stratified_head(test, max(args.limit // 2, 8), args.seed)
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]
    bit_list = [int(b) for b in args.bits.split(",")]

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
    LOGGER.info("teachers ready")

    from transformers import AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    sents_tr = [list(e.sentences) for e in train]
    sents_te = [list(e.sentences) for e in test]
    sl_tr = [[len(stok(s)["input_ids"]) for s in d] for d in sents_tr]
    sl_te = [[len(stok(s)["input_ids"]) for s in d] for d in sents_te]
    bud = lambda L: [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
                     for l in L]
    bud_tr, bud_te = bud(sl_tr), bud(sl_te)

    scorer = train_scorer(args.encoder, sents_tr, ev_tr, etok, device,
                          args.scorer_epochs, args.scorer_lr, args.scorer_bs,
                          args.sent_len, args.max_sent, args.seed)

    def enc_of(d):
        e = etok(d[: args.max_sent], padding=True, truncation=True,
                 max_length=args.sent_len, return_tensors="pt").to(device)
        return e["input_ids"], e["attention_mask"]

    def pad(s, n):
        return np.concatenate([s, np.full(n - len(s), s.min() - 1.0)]) \
            if n > len(s) else s

    @torch.no_grad()
    def fp_scores(sents):
        out = []
        for d in sents:
            a = enc_of(d)
            s = scorer(*a).float().cpu().numpy().astype(np.float64)
            out.append(pad(s, len(d)))
        return out

    sc_tr, sc_te = fp_scores(sents_tr), fp_scores(sents_te)
    sel_tr = [select_by_score(sc_tr[i], sl_tr[i], bud_tr[i]) for i in range(len(train))]
    sel_fp = [select_by_score(sc_te[i], sl_te[i], bud_te[i]) for i in range(len(test))]

    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                     max_len=args.max_len, seed=args.seed)
    lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")
    student, stk, _ = train_arm(args.student, spec, train,
                                [join(e, k) for e, k in zip(train, sel_tr)],
                                ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                meta["n_labels"], device, ml, lcfg)
    student.eval()

    @torch.no_grad()
    def probs_of(texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = stk(list(texts[i:i + bs]), padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt").to(device)
            z = student(**enc).logits.float()
            out.append((torch.sigmoid(z) if ml else F.softmax(z, -1)).cpu().numpy())
        return np.concatenate(out, 0)

    y = np.asarray([e.label for e in test])
    p_fp = probs_of([join(e, k) for e, k in zip(test, sel_fp)])
    ok_fp = (p_fp.argmax(-1) == y)
    LOGGER.info("FP-subset accuracy %.2f", 100 * ok_fp.mean())

    # ---- D7's consequence: how far does the TEACHER's decision move when a
    # boundary sentence is swapped? C(D) = max_j Div(p_T(y|S), p_T(y|S^(j))).
    # The student version below is kept alongside it because the two are
    # different quantities and the draft's C is the teacher one; a deployable
    # method cannot call the teacher, but D7 asks whether the quantity relates
    # to harm at all, not whether it can be served.
    for m, _ in handles:
        m.to(device)
    swap_txt, swap_span = [], []
    for i, ex in enumerate(test):
        kept = list(sel_fp[i])
        rest = [j for j in range(len(sents_te[i])) if j not in set(kept)]
        order = sorted(kept, key=lambda j: sc_te[i][j])          # weakest kept
        cands = []
        for j_out in order[: args.swaps]:
            for j_in in rest[: args.swaps]:
                alt = sorted([j for j in kept if j != j_out] + [j_in])
                cands.append(" ".join(ex.sentences[t] for t in alt))
        swap_span.append((len(swap_txt), len(cands)))
        swap_txt += cands
    base_txt = [join(e, k) for e, k in zip(test, sel_fp)]
    LOGGER.info("D7: %d boundary swaps across %d documents",
                len(swap_txt), len(test))
    pT_base = teacher_probs_for_texts(handles, base_txt, device, ml,
                                      args.max_len).numpy()
    pT_swap = teacher_probs_for_texts(handles, swap_txt, device, ml,
                                      args.max_len).numpy() if swap_txt else None
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    C_teacher = np.zeros(len(test))
    for i, (off, cnt) in enumerate(swap_span):
        if not cnt:
            continue
        q = pT_base[i][None, :].repeat(cnt, 0)
        sub = pT_swap[off:off + cnt]
        mm = 0.5 * (q + sub)
        kl = lambda a, b: (a * (np.log(a + 1e-8) - np.log(b + 1e-8))).sum(-1)
        C_teacher[i] = float((0.5 * kl(sub, mm) + 0.5 * kl(q, mm)).max())

    # ---- consequence: how far does the answer move if the subset moves? ----
    rng = np.random.default_rng(args.seed)
    alt_sets = []
    for k in range(args.alts):
        s_alt = []
        for i in range(len(test)):
            n = len(sc_te[i])
            noise = rng.normal(size=n) * (sc_te[i].std() or 1.0)
            s_alt.append(select_by_score(sc_te[i] + noise, sl_te[i], bud_te[i]))
        alt_sets.append(s_alt)
    js = np.zeros(len(test))
    flip_alt = np.zeros(len(test))
    for s_alt in alt_sets:
        pa = probs_of([join(e, k) for e, k in zip(test, s_alt)])
        m = 0.5 * (p_fp + pa)
        kl = lambda a, b: (a * (np.log(a + 1e-8) - np.log(b + 1e-8))).sum(-1)
        js += 0.5 * kl(p_fp, m) + 0.5 * kl(pa, m)
        flip_alt += (pa.argmax(-1) != p_fp.argmax(-1))
    C_swap = js / len(alt_sets)
    C_altflip = flip_alt / len(alt_sets)
    top2 = np.sort(p_fp, -1)
    C_conf = 1.0 - (top2[:, -1] - top2[:, -2])          # small margin = fragile
    teacher_ent = ens_te.entropy.numpy()
    n_sent = np.array([len(s) for s in sents_te], float)
    C_margin = np.array([-boundary_margin(sc_te[i], sl_te[i], bud_te[i])
                         for i in range(len(test))])
    C_margin[~np.isfinite(C_margin)] = np.nanmin(C_margin[np.isfinite(C_margin)])

    results: Dict[str, dict] = {}
    for b in bit_list:
        t0 = time.time()
        # Q_grad: first-order predicted movement
        d0 = quant_delta(scorer, b)
        qg = []
        for d in sents_te:
            a = enc_of(d)
            qg.append(float(np.abs(jvp_sensitivity(scorer, a, d0)
                                   .float().cpu().numpy()).mean()))
        Q_grad = np.array(qg)

        # Q_sampled / R_sampled: stochastic-rounding draws
        gen = torch.Generator(device=device).manual_seed(args.seed)
        chg = np.zeros(len(test))
        harm_s = np.zeros(len(test))
        for k in range(args.draws):
            dd = quant_delta(scorer, b, stochastic=True, generator=gen)
            sel_d = []
            for i, d in enumerate(sents_te):
                a = enc_of(d)
                with torch.no_grad():
                    base = scorer(*a)
                shift = jvp_sensitivity(scorer, a, dd)
                s = pad((base + shift).float().cpu().numpy().astype(np.float64),
                        len(d))
                sel_d.append(select_by_score(s, sl_te[i], bud_te[i]))
            chg += [set(sel_d[i]) != set(sel_fp[i]) for i in range(len(test))]
            pd_ = probs_of([join(e, k2) for e, k2 in zip(test, sel_d)])
            harm_s += (pd_.argmax(-1) != p_fp.argmax(-1))
        Q_sampled = chg / args.draws
        R_sampled = harm_s / args.draws

        # the label: the real quantized selector, correct -> wrong
        sq = []
        for i, d in enumerate(sents_te):
            a = enc_of(d)
            with torch.no_grad():
                s = scorer.forward_quant(*a, b).float().cpu().numpy()
            sq.append(pad(s.astype(np.float64), len(d)))
        sel_q = [select_by_score(sq[i], sl_te[i], bud_te[i]) for i in range(len(test))]
        p_q = probs_of([join(e, k) for e, k in zip(test, sel_q)])
        ok_q = (p_q.argmax(-1) == y)
        flipped = np.array([set(sel_q[i]) != set(sel_fp[i]) for i in range(len(test))])
        harmful = ok_fp & ~ok_q

        norm = lambda v: ((lambda x: (x - np.nanmin(x))
                           / max(np.nanmax(x) - np.nanmin(x), 1e-12))(vec(v)))
        qn, cn_swap, cn_conf = norm(Q_sampled), norm(C_swap), norm(C_conf)
        preds = {
            "Q_grad": Q_grad, "Q_sampled": Q_sampled,
            "C_margin": C_margin, "C_conf": C_conf, "C_swap": C_swap,
            "C_altflip": C_altflip, "teacher_entropy": vec(teacher_ent),
            "n_sentences": n_sent,
            "QxC_swap": qn * cn_swap, "QxC_conf": qn * cn_conf,
            "Q+C_swap": qn + cn_swap,
            "Qxmax(C)": qn * np.maximum(cn_swap, cn_conf),
            "QxC_altflip": qn * norm(C_altflip),
            # D7's teacher-side consequence and its products
            "C_teacher": C_teacher,
            "QxC_teacher": qn * norm(C_teacher),
            "Q+C_teacher": qn + norm(C_teacher),
            # the trivial baseline that separates Q from a document-length
            # effect: if n_sent x C matches Q x C, the susceptibility factor is
            # contributing length and nothing else
            "n_sent_x_C_teacher": norm(n_sent) * norm(C_teacher),
            "n_sent_x_C_swap": norm(n_sent) * cn_swap,
            "R_sampled": R_sampled,
        }
        row = {
            "flip_rate_pct": 100.0 * float(flipped.mean()),
            "harmful_pct": 100.0 * float(harmful.mean()),
            "harmful_given_flip_pct": 100.0 * float(harmful[flipped].mean())
            if flipped.any() else None,
            "net_accuracy_delta": 100.0 * float(ok_q.mean() - ok_fp.mean()),
            "auroc_harmful": {k: auroc(harmful, v) for k, v in preds.items()},
            "auroc_any_flip": {k: auroc(flipped, v) for k, v in preds.items()},
            "auprc_harmful": {k: auprc(harmful, v) for k, v in preds.items()},
            "topk_precision_harmful": {k: topk_precision(harmful, v, 0.2)
                                       for k, v in preds.items()},
            "topk_recall_harmful": {k: topk_recall(harmful, v, 0.2)
                                    for k, v in preds.items()},
            "spearman_with_realised_harm": {k: spearman(v, R_sampled)
                                            for k, v in preds.items()},
            "harmful_base_rate": float(harmful.mean()),
            # D8: what each estimator costs, in scorer passes per document
            "cost_passes": {"Q_grad": 2, "Q_sampled": 2 * args.draws,
                            "C_swap": args.alts, "QxC_swap": 2 * args.draws + args.alts,
                            "R_sampled": 2 * args.draws + args.draws},
            "seconds": time.time() - t0,
        }
        # every AUROC is nan when no document is harmful — a real answer for
        # a regime where quantization costs nothing, not a failure to report
        results[f"w{b}"] = row
        finite = [k for k in row["auroc_harmful"]
                  if row["auroc_harmful"][k] == row["auroc_harmful"][k]]
        if not finite:
            LOGGER.info("W%d: flips %.1f%% harmful %.1f%% net %+.2f | no harmful "
                        "documents, so no predictor can be scored here", b,
                        row["flip_rate_pct"], row["harmful_pct"],
                        row["net_accuracy_delta"])
            continue
        best = max(finite, key=lambda k: row["auroc_harmful"][k])
        LOGGER.info("W%d: flips %.1f%% harmful %.1f%% (%.1f%% of flips) net %+.2f | "
                    "best harmful predictor %s=%.3f | QxC_swap=%.3f "
                    "Q_sampled=%.3f n_sent=%.3f", b, row["flip_rate_pct"],
                    row["harmful_pct"], row["harmful_given_flip_pct"] or float("nan"),
                    row["net_accuracy_delta"], best, row["auroc_harmful"][best],
                    row["auroc_harmful"]["QxC_swap"],
                    row["auroc_harmful"]["Q_sampled"],
                    row["auroc_harmful"]["n_sentences"])

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}"
                       f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "fp_accuracy": 100 * float(ok_fp.mean()),
               "by_bits": results}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
