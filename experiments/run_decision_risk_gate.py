"""Decision-risk gate: E1 (harmful cases), E2 (risk prediction), E3 (components).

Three questions, one pass, no student *retraining* per arm — so this is the
cheap gate that decides whether the expensive D-CQD training runs are worth
launching at all.

**E1 — is there anything to protect?** `run_faqd_gates.py` established that
quantizing the encoder rewrites the selected subset for a large fraction of
documents while average accuracy barely moves. That is an average over a
population, and the operative quantity for a targeted method is the per-document
transition. Every test document is placed in the 2x2 table

    FP correct / quantized correct     A   (nothing happened)
    FP correct / quantized wrong       B   <- the only cell a method can fix
    FP wrong   / quantized correct     C   (quantization helped, by accident)
    FP wrong   / quantized wrong       D   (already broken)

and the harmful label is H_b(D) = 1[B]. The gap between "subset flipped" and
H_b is the paper's problem definition; if H_b is near zero there is no method.

**E2 — does expected decision risk find those documents?** Every candidate
predictor is scored against H_b by AUROC, AUPRC and precision/recall at the top
20%. The list deliberately includes two predictors that cost nothing and have
already beaten the gradient estimate once (sentence count, boundary margin): a
risk quantity that does not beat those is a length feature with extra steps.

**E3 — do both factors carry information?** Susceptibility alone, consequence
alone, their product, and the sampled form are scored side by side. The
factorization R ~ Q x C also assumes the two factors are unrelated, which is
checked here rather than assumed, and the consequence term is a divergence
standing in for a change of answer, which is checked against the realized
transition.

Nothing here trains a student per arm; one student is trained on FP-selected
text exactly as in `run_faqd_gates.py`, and only the text it reads changes.

Usage::

    python experiments/run_decision_risk_gate.py --dataset imdb --ratio 0.3 \
        --n-docs 200 --bits 4,3
"""

from __future__ import annotations

import argparse
import math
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
from cspkd.faqd import (                                         # noqa: E402
    boundary_margin, budget_boundary, jvp_sensitivity, quant_delta,
)
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, train_arm                   # noqa: E402
from experiments.gate_quant_selection import select_by_score     # noqa: E402
from experiments.run_counterfactual_target import (              # noqa: E402
    teacher_probs_for_texts,
)
from experiments.run_faqd_gates import spearman, train_scorer    # noqa: E402

LOGGER = setup_logging()

# Wall-clock actually spent, by the stage each predictor needs. The paper
# labels predictor cost as "free" / "3.0x" / "several x"; those are ratios
# nobody measured, and the stages differ in kind (a forward-mode derivative,
# a quantized rescoring, teacher inference), so the ratio depends entirely on
# which one dominates. Timed here so the table can state seconds.
COST: Dict[str, float] = {
    "fp_scoring": 0.0,        # baseline selection, needed by every arm
    "jvp_pass": 0.0,          # sigma_hat family
    "quantized_scoring": 0.0, # the realized quantized selection
    "teacher_fp": 0.0,        # teacher on the FP-selected text (P_S)
    "teacher_exchanges": 0.0, # teacher on boundary exchanges -> C
    "teacher_quantized": 0.0, # teacher on the quantized selection -> sampled_R
}

# Wall-clock on a shared machine measures the other tenants as much as the
# work, so the ratio the paper actually claims is counted instead: how many
# sequences each stage pushes through a model. These are exact and reproduce
# anywhere; the seconds above are reported next to them as a sanity check, not
# as the headline.
CALLS: Dict[str, int] = {
    "scorer_fp_sentences": 0,
    "scorer_jvp_sentences": 0,
    "scorer_quant_sentences": 0,
    "teacher_fp_texts": 0,
    "teacher_exchange_texts": 0,
    "teacher_quant_texts": 0,
}


# ---------------------------------------------------------------------------
# Ranking metrics. Implemented here so the gate has no scoring dependency that
# could silently differ from the one the paper reports.
# ---------------------------------------------------------------------------

def _norm_cdf(z: float) -> float:
    """Standard normal CDF via erf, so scipy is not a dependency of the gate."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney U, ties averaged."""
    s, y = np.asarray(score, float), np.asarray(label, int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    sorted_s = s[order]
    i = 0
    while i < len(s):                       # average ranks within tie groups
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auprc(score: np.ndarray, label: np.ndarray) -> float:
    """Average precision, sum over *distinct* thresholds of P(k) * dR(k).

    Ties matter here. Ranking tied documents by array order would credit a
    predictor for an ordering it did not produce, and several of the predictors
    scored below are heavily tied by construction (sentence count is an integer;
    the consequence term is zero wherever the boundary admits no exchange).
    """
    s, y = np.asarray(score, float), np.asarray(label, int)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    # last index of each tied group == the thresholds sklearn steps through
    cut = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[cut]
    prec = tp / (cut + 1.0)
    rec = tp / y.sum()
    return float((np.diff(np.r_[0.0, rec]) * prec).sum())


def at_k(score: np.ndarray, label: np.ndarray, frac: float = 0.2) -> Dict[str, float]:
    s, y = np.asarray(score, float), np.asarray(label, int)
    k = max(1, int(round(frac * len(s))))
    top = np.argsort(-s, kind="mergesort")[:k]
    hit = int(y[top].sum())
    return {"precision_at_k": hit / k,
            "recall_at_k": hit / max(int(y.sum()), 1),
            "k": k}


def _as_doc_scores(name, score, n: int) -> np.ndarray:
    """One score per document.

    A predictor built from a boundary band arrives with a trailing axis (one
    entry per exchange position). Reduce it the same way the consequence term
    is reduced -- worst case over the band -- rather than flattening, which
    would silently misalign scores against labels. Anything still the wrong
    length is a bug worth failing loudly on, naming the predictor.
    """
    a = np.asarray(score, dtype=float)
    if a.ndim > 1:
        # Say which predictor needed this and what shape it arrived in. A
        # reduction that is silently applied is a reduction nobody checks, and
        # the right one differs by predictor: worst-case over a boundary band,
        # but an average over sampling draws, which is what Eq. (1) defines.
        LOGGER.warning("predictor %r arrived with shape %s; reducing over the "
                       "trailing axis. Verify this is the intended reduction.",
                       name, np.shape(score))
    while a.ndim > 1:
        a = np.nanmax(a, axis=-1)
    if a.shape[0] != n:
        raise ValueError(f"predictor {name!r} has {a.shape[0]} scores for {n} "
                         f"documents (original shape {np.shape(score)})")
    return a


def score_predictor(name, score, label) -> dict:
    label = np.asarray(label).ravel()
    score = _as_doc_scores(name, score, len(label))
    row = {"predictor": name, "auroc": auroc(score, label),
           "auprc": auprc(score, label)}
    row.update(at_k(score, label))
    # Capture at 30% is the number the supervision budget is set from: a random
    # gate captures 0.30 of the harmful documents in expectation, so anything
    # at or below that is not selecting.
    c30 = at_k(score, label, frac=0.30)
    row["capture_at_30"] = c30["recall_at_k"]
    row["precision_at_30"] = c30["precision_at_k"]
    return row


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence; bounded, symmetric, defined on zeros."""
    p, q = p.float(), q.float()
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * ((a + 1e-8).log() - (b + 1e-8).log())).sum(-1)
    return (0.5 * kl(p, m) + 0.5 * kl(q, m)).numpy()


# ---------------------------------------------------------------------------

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
    ap.add_argument("--n-docs", type=int, default=200,
                    help="test documents scored. The harmful-case rate is a few "
                         "percent, so AUPRC needs this well above 200 to be "
                         "readable; 200 is a smoke size, not a result size.")
    ap.add_argument("--band-w", type=int, default=1,
                    help="boundary exchanges per document for C(D); each costs "
                         "one further teacher forward pass")
    ap.add_argument("--beta", type=float, default=0.0,
                    help="offset in the margin-only susceptibility "
                         "sigmoid((-m - beta)/tau); 0 keeps the knife edge at "
                         "m=0, which is where the flip actually happens")
    ap.add_argument("--tau", type=float, default=0.05,
                    help="temperature of the sigmoid link for Q_b")
    ap.add_argument("--confound-only", action="store_true",
                    help="run E0 (the margin/length confound) and stop: no "
                         "teacher consequence passes, no student training")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-test", type=int, default=None,
                    help="override the evaluation-split size. The default few "
                         "hundred documents yield single-digit counts of the "
                         "harmful transition, which no contrast can be resolved "
                         "against. Training data is unchanged, so a larger run "
                         "stays directly comparable to a smaller one.")
    ap.add_argument("--where", default="both", choices=["head", "encoder", "both"],
                    help="which stage is fake-quantized. 'both' is the deployment "
                         "setting and the default; the other two attribute a "
                         "selection shift to one stage. Restricts the sigma-hat "
                         "displacement set to the same stage, so the predictor and "
                         "the measured harm refer to the same perturbation.")
    ap.add_argument("--out", default="results/decision_risk")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed,
                                           n_test=args.n_test)
    if args.limit:
        train, test = train[: args.limit], test[: max(args.limit // 2, 8)]
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]
    bit_list = [int(b) for b in args.bits.split(",")]

    # ---- teachers, and the evidence target the selector is distilled from --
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
    bud_tr = [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1) for l in sl_tr]
    bud_te = [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1) for l in sl_te]

    scorer = train_scorer(args.encoder, sents_tr, ev_tr, etok, device,
                          args.scorer_epochs, args.scorer_lr, args.scorer_bs,
                          args.sent_len, args.max_sent, args.seed)

    docs = list(range(min(args.n_docs, len(test))))
    LOGGER.info("scoring %d documents at bits %s", len(docs), bit_list)

    # ---- per-document FP quantities, and the quantized selection ----------
    # Restricting the displacement set to the quantized stage keeps sigma-hat a
    # prediction about the same perturbation the harm is measured under; leaving
    # it at the full set would score a head-only run against encoder movement it
    # never sees.
    def _stage_deltas(d: dict) -> dict:
        if args.where == "both":
            return d
        pre = "encoder." if args.where == "encoder" else "head."
        sub = {k: v for k, v in d.items() if k.startswith(pre)}
        if not sub:
            raise RuntimeError(f"no quantizable weights under {pre!r}; "
                               f"available prefixes: "
                               f"{sorted({k.split('.')[0] for k in d})}")
        return sub

    deltas = {b: _stage_deltas(quant_delta(scorer, b)) for b in bit_list}
    fp_scores: List[np.ndarray] = []
    q_scores: Dict[int, List[np.ndarray]] = {b: [] for b in bit_list}
    sigma: Dict[int, List[float]] = {b: [] for b in bit_list}
    jvp_signed: Dict[int, List[np.ndarray]] = {b: [] for b in bit_list}
    t0 = time.time()
    for i in docs:
        d = sents_te[i][: args.max_sent]
        enc = etok(d, padding=True, truncation=True, max_length=args.sent_len,
                   return_tensors="pt").to(device)
        a = (enc["input_ids"], enc["attention_mask"])
        _t = time.time()
        with torch.no_grad():
            base = scorer(*a)
        COST["fp_scoring"] += time.time() - _t
        CALLS["scorer_fp_sentences"] += int(a[0].shape[0])
        s = base.float().cpu().numpy().astype(np.float64)
        if len(sents_te[i]) > len(s):
            s = np.concatenate([s, np.full(len(sents_te[i]) - len(s), s.min() - 1)])
        fp_scores.append(s)
        for b in bit_list:
            _t = time.time()
            jv = jvp_sensitivity(scorer, a, deltas[b]).float().cpu().numpy()
            COST["jvp_pass"] += time.time() - _t
            CALLS["scorer_jvp_sentences"] += int(a[0].shape[0])
            p = np.abs(jv)
            sigma[b].append(float(p.mean()))
            # The signed per-sentence shift is kept, not just its summary. What
            # moves a selection is the *difference* between two sentences'
            # shifts at the budget boundary, and a document-level magnitude has
            # already thrown the sign and the pairing away.
            jvp_signed[b].append(jv.astype(np.float64))
            _t = time.time()
            with torch.no_grad():
                q = (scorer.forward_quant(*a, b, where=args.where)
                     .float().cpu().numpy().astype(np.float64))
            COST["quantized_scoring"] += time.time() - _t
            CALLS["scorer_quant_sentences"] += int(a[0].shape[0])
            if len(sents_te[i]) > len(q):
                q = np.concatenate([q, np.full(len(sents_te[i]) - len(q), q.min() - 1)])
            q_scores[b].append(q)
    LOGGER.info("  sensitivity pass: %.0fs", time.time() - t0)

    margin = np.array([boundary_margin(fp_scores[j], sl_te[i], bud_te[i])
                       for j, i in enumerate(docs)])
    # The pair the margin is defined on, kept so a susceptibility can be
    # evaluated where the exchange would actually happen instead of over the
    # whole document.
    bnd = [budget_boundary(fp_scores[j], sl_te[i], bud_te[i])
           for j, i in enumerate(docs)]
    n_sent = np.array([len(sents_te[i][: args.max_sent]) for i in docs], float)
    entropy = ens_te.entropy.numpy()[np.array(docs)]

    # Sentence-length shape. The token budget is filled greedily, so a document
    # whose sentences differ widely in length is the one where the fill skips a
    # high-scoring sentence that does not fit -- which is exactly how m(D) goes
    # negative. If these predict a flip as well as the sentence count does, the
    # count is a proxy for the budget rule, not for "more boundary candidates".
    len_cv, len_ratio = [], []
    for i in docs:
        L = np.array(sl_te[i][: args.max_sent], float)
        len_cv.append(float(L.std() / max(L.mean(), 1e-9)) if len(L) > 1 else 0.0)
        len_ratio.append(float(L.max() / max(L.mean(), 1e-9)) if len(L) else 1.0)
    len_cv, len_ratio = np.array(len_cv), np.array(len_ratio)

    sel_fp = [select_by_score(fp_scores[j], sl_te[i], bud_te[i])
              for j, i in enumerate(docs)]
    sel_q = {b: [select_by_score(q_scores[b][j], sl_te[i], bud_te[i])
                 for j, i in enumerate(docs)] for b in bit_list}

    # ---- E0: is the margin a margin, and is sentence count a proxy for it? --
    finite = np.isfinite(margin)
    E0: Dict[str, object] = {
        "margin_median": float(np.median(margin[finite])) if finite.any() else None,
        "margin_negative_pct": float(100.0 * (margin[finite] < 0).mean())
        if finite.any() else None,
        "margin_undefined_pct": float(100.0 * (~finite).mean()),
        "spearman_n_sentences_vs_margin": spearman(n_sent[finite], margin[finite]),
        "spearman_len_cv_vs_margin": spearman(len_cv[finite], margin[finite]),
        "spearman_len_ratio_vs_margin": spearman(len_ratio[finite], margin[finite]),
        "spearman_n_sentences_vs_len_cv": spearman(n_sent, len_cv),
        "auroc_n_sentences_predicts_negative_margin":
            auroc(n_sent[finite], (margin[finite] < 0).astype(int)),
        "auroc_len_cv_predicts_negative_margin":
            auroc(len_cv[finite], (margin[finite] < 0).astype(int)),
    }
    LOGGER.info("E0: margin median %s | negative in %.1f%% | "
                "rho(n_sent,margin)=%.3f rho(len_cv,margin)=%.3f | "
                "AUC(n_sent -> m<0)=%.3f AUC(len_cv -> m<0)=%.3f",
                E0["margin_median"], E0["margin_negative_pct"] or 0.0,
                E0["spearman_n_sentences_vs_margin"],
                E0["spearman_len_cv_vs_margin"],
                E0["auroc_n_sentences_predicts_negative_margin"],
                E0["auroc_len_cv_predicts_negative_margin"])

    # flip prediction, whole and stratified by the sign of the margin
    strat: Dict[str, dict] = {}
    for b in bit_list:
        flipped = np.array([set(sel_q[b][j]) != set(sel_fp[j])
                            for j in range(len(docs))], int)
        sig_b = np.array(sigma[b])
        cand = {"n_sentences": n_sent, "len_cv": len_cv, "len_max_over_mean": len_ratio,
                "margin_neg": -np.where(finite, margin, 0.0),
                "susceptibility_sigma": sig_b}
        row = {"flip_rate": float(flipped.mean()),
               "all": {k: auroc(v, flipped) for k, v in cand.items()}}
        for nm, msk in (("margin_positive", finite & (margin >= 0)),
                        ("margin_negative", finite & (margin < 0))):
            if msk.sum() > 10 and 0 < flipped[msk].sum() < msk.sum():
                row[nm] = {"n": int(msk.sum()),
                           **{k: auroc(v[msk], flipped[msk]) for k, v in cand.items()}}
        strat[f"w{b}"] = row
        LOGGER.info("E0 W%d flip %.1f%% | all: n_sent %.3f len_cv %.3f sigma %.3f",
                    b, 100 * flipped.mean(), row["all"]["n_sentences"],
                    row["all"]["len_cv"], row["all"]["susceptibility_sigma"])
        for nm in ("margin_positive", "margin_negative"):
            if nm in row:
                LOGGER.info("      %-16s n=%3d  n_sent %.3f  len_cv %.3f  sigma %.3f",
                            nm, row[nm]["n"], row[nm]["n_sentences"],
                            row[nm]["len_cv"], row[nm]["susceptibility_sigma"])
    E0["flip_prediction_by_margin_sign"] = strat

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}"
                       # only tagged when it is not the deployment setting, so
                       # the filenames already on disk keep resolving
                       f"{'' if args.where == 'both' else '__' + args.where}"
                       f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if args.confound_only:
        save_json({"config": vars(args), "E0_margin_confound": E0}, out)
        print(f"# wrote {out}")
        return

    # ---- consequence C(D), and the sampled risk on the realized subset ----
    join = lambda i, k: " ".join(test[i].sentences[j] for j in sorted(k)) or \
        test[i].sentences[0]
    LOGGER.info("consequence: teacher on boundary exchanges (w=%d)", args.band_w)
    txt_S, exch, exch_span = [], [], []
    for j, i in enumerate(docs):
        txt_S.append(join(i, sel_fp[j]))
        kept = sorted(sel_fp[j], key=lambda x: -fp_scores[j][x])
        drop = sorted([x for x in range(len(sents_te[i])) if x not in set(sel_fp[j])],
                      key=lambda x: -fp_scores[j][x])
        start = len(exch)
        for w in range(args.band_w):
            if w < len(kept) and w < len(drop):
                alt = (set(sel_fp[j]) - {kept[-(w + 1)]}) | {drop[w]}
                exch.append(join(i, alt))
        exch_span.append((start, len(exch)))
    _t = time.time()
    P_S = teacher_probs_for_texts(handles, txt_S, device, ml, args.max_len)
    COST["teacher_fp"] += time.time() - _t
    CALLS["teacher_fp_texts"] += len(txt_S)
    _t = time.time()
    P_ex = teacher_probs_for_texts(handles, exch, device, ml, args.max_len) \
        if exch else torch.zeros(0, P_S.shape[1])
    COST["teacher_exchanges"] += time.time() - _t
    CALLS["teacher_exchange_texts"] += len(exch)

    C = np.zeros(len(docs))
    for j, (lo, hi) in enumerate(exch_span):
        if hi > lo:
            d = js_divergence(P_ex[lo:hi], P_S[j].unsqueeze(0).expand(hi - lo, -1))
            C[j] = float(d.max())

    R_sampled: Dict[int, np.ndarray] = {}
    for b in bit_list:
        _t = time.time()
        P_q = teacher_probs_for_texts(handles, [join(i, sel_q[b][j])
                                                for j, i in enumerate(docs)],
                                      device, ml, args.max_len)
        COST["teacher_quantized"] += time.time() - _t
        CALLS["teacher_quant_texts"] += len(docs)
        R_sampled[b] = js_divergence(P_q, P_S)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()

    # ---- one student, trained on FP-selected text -------------------------
    sc_tr = []
    for i in range(len(train)):
        d = sents_tr[i][: args.max_sent]
        enc = etok(d, padding=True, truncation=True, max_length=args.sent_len,
                   return_tensors="pt").to(device)
        with torch.no_grad():
            s = scorer(enc["input_ids"], enc["attention_mask"]).float().cpu().numpy()
        if len(sents_tr[i]) > len(s):
            s = np.concatenate([s, np.full(len(sents_tr[i]) - len(s), s.min() - 1)])
        sc_tr.append(s.astype(np.float64))
    sel_train = [select_by_score(sc_tr[i], sl_tr[i], bud_tr[i]) for i in range(len(train))]
    spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                     max_len=args.max_len, seed=args.seed)
    student, stk, _ = train_arm(
        args.student, spec, train,
        [" ".join(e.sentences[j] for j in sorted(k)) for e, k in zip(train, sel_train)],
        ens_tr.probs.numpy(), ens_tr.entropy.numpy(), meta["n_labels"],
        device, ml, LossConfig(multilabel=ml, prunediff_anchor="teacher_full"))

    y = np.array([test[i].label for i in docs])

    @torch.no_grad()
    def correct(texts):
        out = []
        for i in range(0, len(texts), 32):
            enc = stk(list(texts[i:i + 32]), padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt").to(device)
            out.append(student(**enc).logits.float().argmax(-1).cpu().numpy())
        return (np.concatenate(out) == y).astype(int)

    ok_fp = correct(txt_S)

    # ---- E1 / E2 / E3 ------------------------------------------------------
    E1: Dict[str, dict] = {}
    E2: Dict[str, list] = {}
    E2_RAW: Dict[str, dict] = {}
    E3: Dict[str, dict] = {}
    for b in bit_list:
        ok_q = correct([join(i, sel_q[b][j]) for j, i in enumerate(docs)])
        harmful = ((ok_fp == 1) & (ok_q == 0)).astype(int)
        flipped = np.array([set(sel_q[b][j]) != set(sel_fp[j])
                            for j in range(len(docs))], int)
        E1[f"w{b}"] = {
            "n": len(docs),
            "A_both_correct": int(((ok_fp == 1) & (ok_q == 1)).sum()),
            "B_harmful": int(harmful.sum()),
            "C_repaired": int(((ok_fp == 0) & (ok_q == 1)).sum()),
            "D_both_wrong": int(((ok_fp == 0) & (ok_q == 0)).sum()),
            "subset_flip_rate": float(flipped.mean()),
            "harmful_rate": float(harmful.mean()),
            "harmful_given_flip": float(harmful[flipped == 1].mean())
            if flipped.any() else None,
            "fp_accuracy": float(ok_fp.mean()),
            "quantized_accuracy": float(ok_q.mean()),
        }
        LOGGER.info("E1 W%d: flip %.1f%% -> harmful %.1f%% (B=%d of %d)", b,
                    100 * flipped.mean(), 100 * harmful.mean(),
                    int(harmful.sum()), len(docs))

        sig = np.array(sigma[b])
        finite_m = np.where(np.isfinite(margin), margin, np.nanmax(margin[np.isfinite(margin)])
                            if np.isfinite(margin).any() else 0.0)
        raw = sig - finite_m
        Q = 1.0 / (1.0 + np.exp(-raw / max(args.tau, 1e-6)))
        # Susceptibility from the margin alone, with no gradient estimate. If
        # this times consequence matches Q_b x C, then sigma_hat is not adding
        # information and the quantization-specific half of the risk collapses
        # to a property of the selection geometry.
        Q_margin = 1.0 / (1.0 + np.exp(-(-finite_m - args.beta)
                                       / max(args.tau, 1e-6)))
        # Oracle susceptibility: not an estimate of whether quantization moves
        # this document's selection, but the realised answer, read off the
        # quantized forward pass. It is unavailable at deployment by
        # construction -- that is the point. If the risk factorization still
        # fails to beat consequence alone when the susceptibility factor is
        # *exactly right*, then the ceiling is the factorization, and no better
        # estimator of sigma_hat can rescue it. If instead the oracle version
        # wins clearly, the gap is an estimation problem and sigma_hat is worth
        # improving.
        oracle_flip = np.array([set(sel_q[b][j]) != set(sel_fp[j])
                                for j in range(len(docs))], float)
        oracle_shift = np.array([
            float(np.max(np.abs(np.asarray(q_scores[b][j], float)
                                - np.asarray(fp_scores[j], float))))
            for j in range(len(docs))], float)
        # --- susceptibility redesigned as a boundary-crossing probability ----
        # The oracle run said the discrete event carries the signal and the
        # magnitude does not: oracle_flip beat oracle_shift by 0.10-0.20 AUROC,
        # and oracle_shift was at chance on its own. sigma_hat as currently
        # defined is a magnitude -- the mean |JVP| over the document -- so it is
        # estimating the quantity that was just shown not to matter.
        #
        # These estimate the event instead. A selection changes when the last
        # kept sentence and the first dropped one swap order, so the relevant
        # perturbation is the *difference* of their two shifts, read against the
        # margin that separates them. Treating that difference as Gaussian with
        # scale s gives P(swap) = Phi(-m / s). Everything here is still
        # computable without quantizing: the JVP is a forward-mode directional
        # derivative along the weight residual.
        def _pair_terms(j):
            _, lo, hi = bnd[j]
            g = jvp_signed[b][j]
            if lo is None or hi is None or lo >= len(g) or hi >= len(g):
                return None                     # no admissible exchange
            return float(g[lo]), float(g[hi])

        sigma_max, sigma_pair, p_flip = [], [], []
        for j in range(len(docs)):
            t = _pair_terms(j)
            g = jvp_signed[b][j]
            sigma_max.append(float(np.abs(g).max()) if len(g) else 0.0)
            if t is None:
                sigma_pair.append(0.0)
                p_flip.append(0.0)              # cannot flip -> zero risk
                continue
            g_lo, g_hi = t
            d = abs(g_lo - g_hi)
            sigma_pair.append(d)
            s = float(np.hypot(g_lo, g_hi))
            m = margin[j]
            if not np.isfinite(m):
                p_flip.append(0.0)
            elif s <= 1e-12:
                p_flip.append(1.0 if m < 0 else 0.0)
            else:
                p_flip.append(float(_norm_cdf(-m / s)))
        sigma_max = np.array(sigma_max)
        sigma_pair = np.array(sigma_pair)
        p_flip = np.array(p_flip)

        preds = {
            "sigma_max": sigma_max,
            "sigma_pair": sigma_pair,
            "p_flip": p_flip,
            "p_flip_x_C": p_flip * C,
            "sigma_pair_x_C": sigma_pair * C,
            "oracle_flip": oracle_flip,
            "oracle_flip_x_C": oracle_flip * C,
            "oracle_shift": oracle_shift,
            "oracle_shift_x_C": oracle_shift * C,
            "n_sentences": n_sent,
            "Q_margin_only": Q_margin,
            "Q_margin_x_C": Q_margin * C,
            "margin_neg": -finite_m,
            "susceptibility_sigma": sig,
            "sigma_minus_margin": raw,
            "Q_b": Q,
            "teacher_entropy": entropy,
            "consequence_C": C,
            "n_sentences_x_C": n_sent * C,
            "Q_x_C": Q * C,
            "sampled_R": R_sampled[b],
        }
        E2[f"w{b}"] = [score_predictor(k, v, harmful) for k, v in preds.items()]
        # Per-document scores and labels, so the contrasts between predictors can
        # be bootstrapped paired-by-document later. An AUROC alone only supports
        # a between-seed comparison, and with 5-15 harmful positives per cell
        # three seeds cannot separate gaps of the size these predictors differ by.
        E2_RAW[f"w{b}"] = {
            "harmful": harmful.astype(int).tolist(),
            "scores": {k: np.asarray(_as_doc_scores(k, v, len(harmful)),
                                     float).tolist()
                       for k, v in preds.items()},
        }
        for r in sorted(E2[f"w{b}"], key=lambda r: -(r["auroc"] or 0)):
            LOGGER.info("   %-22s AUROC %.3f  AUPRC %.3f  P@20 %.3f  R@20 %.3f",
                        r["predictor"], r["auroc"], r["auprc"],
                        r["precision_at_k"], r["recall_at_k"])

        # length-stratified AUROC: a gain must survive controlling for length
        strata = {}
        med = float(np.median(n_sent))
        for nm, msk in (("short", n_sent <= med), ("long", n_sent > med)):
            if msk.sum() > 10 and harmful[msk].sum() > 0:
                strata[nm] = {k: auroc(_as_doc_scores(k, v, len(harmful))[msk],
                                       harmful[msk])
                              for k, v in preds.items()}

        E3[f"w{b}"] = {
            "factorization": {
                "spearman_QxC_vs_sampled": spearman(Q * C, R_sampled[b]),
                "spearman_Q_vs_C": spearman(Q, C),
                "auroc_gap_sampled_minus_product":
                    auroc(R_sampled[b], harmful) - auroc(Q * C, harmful),
            },
            "kl_is_a_surrogate_for_harm": {
                "spearman_C_vs_harmful": spearman(C, harmful),
                "spearman_sampledR_vs_harmful": spearman(R_sampled[b], harmful),
            },
            "auroc_by_length_stratum": strata,
        }

    save_json({"config": vars(args),
               "E0_margin_confound": E0,
               "E1_harmful_cases": E1,
               "E2_risk_prediction": E2,
               "E2_per_document": E2_RAW,
               "cost_seconds": COST,
               "cost_calls": CALLS,
               "E3_components": E3}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
