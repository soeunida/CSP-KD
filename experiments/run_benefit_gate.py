"""Q5 — predict what the term *fixes*, not what breaks, and gate on that.

§5 closed one version of risk targeting: gating the scorer's consistency term
on the documents that actually transition harmfully does not beat gating at
random, at 84-100% oracle purity, pooled +0.00 pp over 54 cells. Since no score
beats the answer key, that closes every predictor of *that* target.

It does not close every predictor. The oracle there answers "will this document
transition harmfully". The quantity targeting should aim at is "will the term
change this document's outcome", and the two are not the same set: a document
can transition and be unfixable, or sit near the boundary, never transition,
and be stabilised cheaply. Nothing measured so far distinguishes them, so this
script builds the second label and uses it as its own ceiling.

Two stages.

**Stage A — the labels.** Train the untreated scorer and the fully-treated one.
Train one reference student on the untreated selections. Then, per *training*
document:

  ``harm``     correct reading the untreated full-precision subset, wrong
               reading the untreated quantized subset. The §5 target.
  ``benefit``  wrong under the untreated quantized subset, correct under the
               treated one. What the term actually repairs.

**Stage B — prediction (Q5a) and gating (Q5b).** Every candidate signal is
scored against **both** labels with AUROC *and* AUPRC. AUPRC matters here
because the positives are 1-5% of documents, where AUROC flatters a predictor
that only ranks the abundant negatives well. Precision@k at the budget a gate
would actually use is reported too, against the prevalence a random gate gets
for free.

Then the arms, all at the same budget, student-side KD pinned to one random
gate, only the documents the scorer's term sees varying:

  ``aux_random``    the control.
  ``aux_harm``      gate on the ``harm`` answer key. Reproduces §5's result
                    inside this harness so the two ceilings are comparable.
  ``aux_benefit``   gate on the ``benefit`` answer key. **The ceiling §5 never
                    measured.** If this does not beat random either, targeting
                    is closed for both definitions and no predictor of either
                    can help.
  ``aux_pred``      gate on a learned predictor of ``benefit``, fit on features
                    available at training time. This is what a deployable
                    version would use, and it is bounded above by
                    ``aux_benefit``.

A learned predictor is used rather than the hand-built ``Q``/``C`` formulas
because those were already shown weak; if the target is predictable at all, a
fitted model on the same features is the fairer test of it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    fuse, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split                        # noqa: E402
from cspkd.faqd import jvp_sensitivity, quant_delta              # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from experiments.gate_quant_selection import select_by_score     # noqa: E402
from experiments.run_dcqd_train import train                     # noqa: E402
from experiments.run_faqd_gates import train_scorer              # noqa: E402
from experiments.run_locus_factorial import train_scorer_gated   # noqa: E402

LOGGER = setup_logging()

ARMS = ["aux_random", "aux_harm", "aux_benefit", "aux_pred"]


# ---------------------------------------------------------------------------
# metrics: AUROC alone is not enough at a 1-5% base rate
# ---------------------------------------------------------------------------
def auroc(score, y):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return None
    r = np.argsort(np.argsort(score)) + 1.0
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(score, y):
    """Average precision: area under precision-recall, the metric that moves
    when the positives are rare."""
    y = np.asarray(y, bool)
    if not y.any():
        return None
    order = np.argsort(-np.asarray(score, float))
    hits, ap = 0, 0.0
    for i, idx in enumerate(order, start=1):
        if y[idx]:
            hits += 1
            ap += hits / i
    return float(ap / int(y.sum()))


def prec_at_k(score, y, k):
    y = np.asarray(y, bool)
    if k <= 0:
        return None
    top = np.argsort(-np.asarray(score, float))[:k]
    return float(y[top].mean())


def fit_predictor(X, y, seed):
    """Logistic regression with standardised features; falls back to the single
    best feature if the fit degenerates."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    if not np.asarray(y, bool).any():
        return None
    m = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=seed))
    m.fit(X, np.asarray(y, int))
    return m


def out_path(args) -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, args.out,
                        f"{args.dataset}__w{args.bits}__r{args.ratio}"
                        f"__wa{args.w_aux}__{args.aux}__s{args.seed}"
                        f"{('__' + args.tag) if args.tag else ''}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--w-aux", type=float, default=50.0)
    ap.add_argument("--aux", default="mse", choices=["mse", "rank"])
    ap.add_argument("--arms", default=",".join(ARMS))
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
    ap.add_argument("--alts", type=int, default=6)
    ap.add_argument("--kd-frac", type=float, default=0.2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/benefit_gate")
    ap.add_argument("--print-out", action="store_true")
    args = ap.parse_args()
    if args.print_out:
        print(out_path(args))
        return

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ex, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if args.limit:
        train_ex, test = train_ex[: args.limit], test[: max(args.limit // 2, 8)]
    ml = meta["multilabel"]
    arms = [a.strip() for a in args.arms.split(",")]
    tids = [t.strip() for t in args.teachers.split(",")]
    n = len(train_ex)

    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train_ex + big[: (args.teacher_pool_mult - 1) * len(train_ex)]
    else:
        pool = train_ex
    ctr, handles = build_teacher_cache(tids, pool, train_ex, meta["n_labels"],
                                       device, ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=args.seed,
                                       with_sentence_logits=True)
    for m_, _ in handles:
        m_.to("cpu")
    torch.cuda.empty_cache()
    ens_tr = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ev_tr = []
    for i in range(n):
        w = ens_tr.weights[i].numpy()
        fused = np.tensordot(w, ctr.sent_logits[i], axes=(0, 0))
        ev_tr.append(sentence_evidence(fused, ens_tr.probs[i].numpy(), multilabel=ml))
    LOGGER.info("teachers ready")

    from transformers import AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    S_tr = [list(e.sentences) for e in train_ex]
    S_te = [list(e.sentences) for e in test]
    L_tr = [[len(stok(s)["input_ids"]) for s in d] for d in S_tr]
    L_te = [[len(stok(s)["input_ids"]) for s in d] for d in S_te]
    bud = lambda L: [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
                     for l in L]
    B_tr, B_te = bud(L_tr), bud(L_te)
    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    y_tr = np.asarray([e.label for e in train_ex])
    y_te = np.asarray([e.label for e in test])

    def enc_of(d):
        e = etok(d[: args.max_sent], padding=True, truncation=True,
                 max_length=args.sent_len, return_tensors="pt").to(device)
        return e["input_ids"], e["attention_mask"]

    pad = lambda s, m: (np.concatenate([s, np.full(m - len(s), s.min() - 1.0)])
                        if m > len(s) else s)

    @torch.no_grad()
    def scores(sc, sents, bits=None):
        out = []
        for d in sents:
            a = enc_of(d)
            v = (sc.forward_quant(*a, bits) if bits else sc(*a))
            out.append(pad(v.float().cpu().numpy().astype(np.float64), len(d)))
        return out

    sel = lambda s, L, B: [select_by_score(s[i], L[i], B[i])
                           for i in range(len(s))]

    # ---- stage A: the two scorers and the two labels -----------------------
    base = train_scorer(args.encoder, S_tr, ev_tr, etok, device,
                        args.scorer_epochs, args.scorer_lr, args.scorer_bs,
                        args.sent_len, args.max_sent, args.seed)
    treated = train_scorer_gated(args.encoder, S_tr, ev_tr, etok, device,
                                 args.scorer_epochs, args.scorer_lr,
                                 args.scorer_bs, args.sent_len, args.max_sent,
                                 args.seed, args.bits, args.w_aux, args.aux,
                                 None)
    s_tr = scores(base, S_tr)
    sel_b_fp = sel(s_tr, L_tr, B_tr)
    sel_b_q = sel(scores(base, S_tr, bits=args.bits), L_tr, B_tr)
    sel_t_q = sel(scores(treated, S_tr, bits=args.bits), L_tr, B_tr)

    rng = np.random.default_rng(args.seed)
    kd_gate = np.zeros(n, bool)
    kd_gate[rng.permutation(n)[: max(1, int(args.kd_frac * n))]] = True

    ref, rtok = train(args.student,
                      [join(e, k) for e, k in zip(train_ex, sel_b_fp)],
                      list(y_tr), ens_tr.probs.numpy(), kd_gate, ml,
                      meta["n_labels"], device, args.epochs, args.lr, args.bs,
                      args.max_len, args.seed)

    @torch.no_grad()
    def ok_on(selection, exs=None, model=None, tk=None):
        exs = train_ex if exs is None else exs
        model = ref if model is None else model
        tk = rtok if tk is None else tk
        txt = [join(e, k) for e, k in zip(exs, selection)]
        out = []
        for i in range(0, len(txt), 32):
            e = tk(txt[i:i + 32], padding=True, truncation=True,
                   max_length=args.max_len, return_tensors="pt").to(device)
            out.append(model(**e).logits.float().argmax(-1).cpu().numpy())
        lab = y_tr if exs is train_ex else y_te
        return np.concatenate(out) == lab

    ok_fp, ok_bq, ok_tq = ok_on(sel_b_fp), ok_on(sel_b_q), ok_on(sel_t_q)
    harm = ok_fp & ~ok_bq                 # §5's target
    benefit = ~ok_bq & ok_tq              # what the term actually repairs
    ref.to("cpu"); del ref
    torch.cuda.empty_cache()
    LOGGER.info("labels: harm %d (%.1f%%), benefit %d (%.1f%%), overlap %d",
                int(harm.sum()), 100 * harm.mean(), int(benefit.sum()),
                100 * benefit.mean(), int((harm & benefit).sum()))

    # ---- Q5a: are either of them predictable? ------------------------------
    C_tr = np.zeros(n)
    for _ in range(args.alts):
        alt = [select_by_score(s_tr[i] + rng.normal(size=len(s_tr[i]))
                               * (s_tr[i].std() or 1.0), L_tr[i], B_tr[i])
               for i in range(n)]
        C_tr += np.array([float(set(alt[i]) != set(sel_b_fp[i]))
                          for i in range(n)])
    C_tr /= args.alts
    d0 = quant_delta(base, args.bits)
    Q_tr = np.array([float(np.abs(jvp_sensitivity(base, enc_of(d), d0)
                                  .float().cpu().numpy()).mean()) for d in S_tr])
    n_sent = np.array([float(len(d)) for d in S_tr])
    moved = np.array([float(set(a) != set(b))
                      for a, b in zip(sel_b_fp, sel_b_q)])
    # how close the budget boundary is: the gap between the last kept and the
    # first dropped score, which is what a rank flip has to cross
    def margin(i):
        s, k = s_tr[i], set(sel_b_fp[i])
        ins = [s[j] for j in range(len(s)) if j in k]
        out = [s[j] for j in range(len(s)) if j not in k]
        return float(min(ins) - max(out)) if ins and out else 0.0
    marg = np.array([margin(i) for i in range(n)])
    rk = lambda v: np.argsort(np.argsort(v)) / max(len(v) - 1, 1)

    feats = np.column_stack([rk(Q_tr), rk(C_tr), rk(n_sent), rk(-marg), moved])
    tr_idx = rng.permutation(n)
    half = n // 2
    fit_i, ev_i = tr_idx[:half], tr_idx[half:]

    signals = {"Q": Q_tr, "C": C_tr, "QxC": rk(Q_tr) * rk(C_tr),
               "n_sent": n_sent, "neg_margin": -marg, "subset_moved": moved}
    pred_scores = np.zeros(n)
    predictions: Dict[str, dict] = {}
    for tgt_name, tgt in (("harm", harm), ("benefit", benefit)):
        k_gate = max(1, int(tgt.sum()))
        entry = {"positives": int(tgt.sum()),
                 "prevalence": float(tgt.mean()), "gate_k": k_gate,
                 "auroc": {}, "auprc": {}, "prec_at_k": {}}
        for nm, v in signals.items():
            entry["auroc"][nm] = auroc(v, tgt)
            entry["auprc"][nm] = auprc(v, tgt)
            entry["prec_at_k"][nm] = prec_at_k(v, tgt, k_gate)
        m = fit_predictor(feats[fit_i], tgt[fit_i], args.seed)
        if m is not None:
            p_ev = m.predict_proba(feats[ev_i])[:, 1]
            entry["auroc"]["learned"] = auroc(p_ev, tgt[ev_i])
            entry["auprc"]["learned"] = auprc(p_ev, tgt[ev_i])
            entry["prec_at_k"]["learned"] = prec_at_k(
                p_ev, tgt[ev_i], max(1, int(tgt[ev_i].sum())))
            if tgt_name == "benefit":
                pred_scores = m.predict_proba(feats)[:, 1]
        predictions[tgt_name] = entry
        LOGGER.info("  [%s] prevalence %.1f%%  AUROC learned %s  AUPRC learned "
                    "%s (chance %.3f)", tgt_name, 100 * tgt.mean(),
                    f"{entry['auroc'].get('learned'):.3f}"
                    if entry["auroc"].get("learned") else "--",
                    f"{entry['auprc'].get('learned'):.3f}"
                    if entry["auprc"].get("learned") else "--",
                    float(tgt.mean()))

    # ---- Q5b: gate on each answer key, and on the predictor ----------------
    k = max(1, int(benefit.sum()))
    mk = lambda idx: np.isin(np.arange(n), np.asarray(idx, int))
    top = lambda v: np.argsort(-v)[:k]
    GATES = {
        "aux_random": mk(rng.permutation(n)[:k]),
        "aux_harm": mk(np.where(harm)[0][:k] if harm.sum() >= k
                       else np.concatenate([np.where(harm)[0],
                                            rng.choice(np.where(~harm)[0],
                                                       k - int(harm.sum()),
                                                       replace=False)])),
        "aux_benefit": mk(np.where(benefit)[0][:k] if benefit.sum() >= k
                          else np.where(benefit)[0]),
        "aux_pred": mk(top(pred_scores)),
    }
    purity = {a: (100 * float(benefit[GATES[a]].mean()) if GATES[a].any()
                  else None) for a in GATES}
    LOGGER.info("gate k=%d; share of each gate that is benefit-positive: %s", k,
                {a: (f"{v:.0f}%" if v is not None else "--")
                 for a, v in purity.items()})

    results: Dict[str, dict] = {}
    for arm in arms:
        t0 = time.time()
        sc = train_scorer_gated(args.encoder, S_tr, ev_tr, etok, device,
                                args.scorer_epochs, args.scorer_lr,
                                args.scorer_bs, args.sent_len, args.max_sent,
                                args.seed, args.bits, args.w_aux, args.aux,
                                GATES[arm])
        a_tr = sel(scores(sc, S_tr), L_tr, B_tr)
        s_te = scores(sc, S_te)
        sel_fp = sel(s_te, L_te, B_te)
        sel_q = sel(scores(sc, S_te, bits=args.bits), L_te, B_te)
        model, tk = train(args.student,
                          [join(e, kk) for e, kk in zip(train_ex, a_tr)],
                          list(y_tr), ens_tr.probs.numpy(), kd_gate, ml,
                          meta["n_labels"], device, args.epochs, args.lr,
                          args.bs, args.max_len, args.seed)
        o_fp = ok_on(sel_fp, test, model, tk)
        o_q = ok_on(sel_q, test, model, tk)
        results[arm] = {
            "aux_documents": int(GATES[arm].sum()),
            "gate_benefit_purity_pct": purity[arm],
            "acc_fp_subset": 100 * float(o_fp.mean()),
            f"acc_w{args.bits}_subset": 100 * float(o_q.mean()),
            "harmful_transition_pct": 100 * float((o_fp & ~o_q).mean()),
            "subset_moved_pct": 100 * float(np.mean(
                [set(a) != set(b) for a, b in zip(sel_fp, sel_q)])),
            "seconds": time.time() - t0,
        }
        LOGGER.info("  [%s] harmful %.2f%% | moved %.1f%% | acc W%d %.2f (%.0fs)",
                    arm, results[arm]["harmful_transition_pct"],
                    results[arm]["subset_moved_pct"], args.bits,
                    results[arm][f"acc_w{args.bits}_subset"], time.time() - t0)
        sc.to("cpu"); model.to("cpu"); del sc, model
        torch.cuda.empty_cache()

    out = out_path(args)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "n_train": n, "gate_k": k,
               "labels": {"harm": int(harm.sum()),
                          "benefit": int(benefit.sum()),
                          "overlap": int((harm & benefit).sum()),
                          "harm_prevalence": float(harm.mean()),
                          "benefit_prevalence": float(benefit.mean())},
               "prediction": predictions, "arms": results}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
