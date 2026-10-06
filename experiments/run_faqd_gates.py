"""FAQD gates F1-F3: is there anything for fragility-aware training to fix?

FAQD proposes predicting how far quantization will move each sentence's
selection score, calling a document fragile when that shift exceeds the margin
at the budget boundary, and spending a margin-widening loss only there. Three
things have to be true before any of that is worth training, and none of them
needs the method implemented to check:

**F1 — is the prediction any good?** ``sigma_hat`` is a first-order directional
derivative along the quantization displacement, computed without ever running
the quantized network. It is scored against the shift the quantized network
actually produces. It is also scored against three trivial proxies (document
length, sentence count, score spread): if one of those predicts the shift as
well, the gradient machinery is not earning its cost and STEP 1 reduces to a
heuristic.

**F2 — is "fragile" a selective category?** The efficiency claim is that the
intervention is sparse. The existing quantization gate put the median relative
margin at 0.0038 against INT4 score noise of 0.1086 — two orders apart. If
essentially every document comes out fragile at the target bit-width, then
"intervene only where it is risky" is intervening everywhere and the sparsity
contribution is gone before the loss is written.

**F3 — does fragility predict harm?** This is the one that decides the
premise. Gate 1 closed across 27 cells: quantized selection keeps as little as
16% of the full-precision subset and accuracy does not move. That was an
*average*. The remaining way FAQD's motivation survives is if the cost is
concentrated in the fragile documents and washed out by the robust ones. So a
single student is trained on FP-selected text and evaluated on
quantized-selected text, and the accuracy change is reported **separately for
the fragile and robust subsets**. If fragile documents lose no more than robust
ones, there is nothing for a margin loss to protect and F4-F8 should not run.

Usage::

    python experiments/run_faqd_gates.py --dataset imdb --ratio 0.3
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
from cspkd.data import load_dataset_split, stratified_head                        # noqa: E402
from cspkd.faqd import (                                         # noqa: E402
    boundary_margin, budget_boundary, fragile_mask, jvp_sensitivity,
    quant_delta,
)
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.qacd import SentenceScorer, collate_documents, score_batch  # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402
from experiments.gate_quant_selection import select_by_score     # noqa: E402

LOGGER = setup_logging()


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else float("nan")


def train_scorer(encoder_id, docs, targets, tok, device, epochs, lr, bs,
                 max_len, max_sent, seed):
    """The deployable selector: encoder + head, distilled from teacher evidence."""
    from transformers import AutoModel
    import torch.nn.functional as F
    set_seed(seed)
    # eager attention: the fused SDPA kernel has no forward-AD rule, and F1
    # needs a directional derivative through this model
    enc = AutoModel.from_pretrained(encoder_id, attn_implementation="eager")
    model = SentenceScorer(enc, dim=enc.config.hidden_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    order = np.arange(len(docs))
    for ep in range(epochs):
        rng.shuffle(order)
        model.train()
        tot, nb = 0.0, 0
        for b0 in range(0, len(order), bs):
            b = order[b0:b0 + bs]
            ids, am, mask, tgt = collate_documents(
                [docs[i] for i in b], [targets[i] for i in b], tok, max_len,
                max_sent, device)
            s = score_batch(model, ids, am)
            neg = torch.finfo(s.dtype).min
            loss = -(F.softmax(tgt.masked_fill(~mask, neg), -1)
                     * F.log_softmax(s.masked_fill(~mask, neg), -1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1
        LOGGER.info("  scorer epoch %d/%d loss=%.4f", ep + 1, epochs, tot / max(nb, 1))
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", default="8,6,4,3")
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
    ap.add_argument("--sr-samples", type=int, default=4,
                    help="stochastic-rounding draws for the sigma variance")
    ap.add_argument("--n-sens", type=int, default=200,
                    help="documents used for F1 (one paired pass each)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/faqd")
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

    # ---- teachers and the evidence target the selector is distilled from ---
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
    bud_te = [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
              for l in sl_te]
    bud_tr = [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
              for l in sl_tr]

    scorer = train_scorer(args.encoder, sents_tr, ev_tr, etok, device,
                          args.scorer_epochs, args.scorer_lr, args.scorer_bs,
                          args.sent_len, args.max_sent, args.seed)

    # ---- F1 / F2: predicted vs measured shift, and how many are fragile ----
    LOGGER.info("F1/F2: sensitivity on %d documents",
                min(args.n_sens, len(test)))
    # a prefix of the test split is one class on a binary corpus, so F1/F2
    # would be measured on a biased sample; sample across labels instead
    _sens_rng = np.random.default_rng(args.seed)
    sens_docs = sorted(_sens_rng.permutation(len(test))[:min(args.n_sens, len(test))].tolist())
    deltas = {b: quant_delta(scorer, b) for b in bit_list}
    sr_deltas = {b: [quant_delta(scorer, b, stochastic=True)
                     for _ in range(args.sr_samples)] for b in bit_list}

    fp_scores: List[np.ndarray] = []
    pred: Dict[int, List[np.ndarray]] = {b: [] for b in bit_list}
    meas: Dict[int, List[np.ndarray]] = {b: [] for b in bit_list}
    sr_sd: Dict[int, List[float]] = {b: [] for b in bit_list}
    t0 = time.time()
    for i in sens_docs:
        d = sents_te[i][: args.max_sent]
        enc = etok(d, padding=True, truncation=True, max_length=args.sent_len,
                   return_tensors="pt").to(device)
        a = (enc["input_ids"], enc["attention_mask"])
        with torch.no_grad():
            base = scorer(*a)
        fp_scores.append(base.float().cpu().numpy().astype(np.float64))
        for b in bit_list:
            p = jvp_sensitivity(scorer, a, deltas[b]).float().cpu().numpy()
            with torch.no_grad():
                q = scorer.forward_quant(*a, b)
            pred[b].append(np.abs(p))
            meas[b].append(np.abs((q - base).float().cpu().numpy()))
            draws = np.stack([np.abs(jvp_sensitivity(scorer, a, dd)
                                     .float().cpu().numpy())
                              for dd in sr_deltas[b]])
            sr_sd[b].append(float(draws.std(0).mean()))
    LOGGER.info("  %d documents x %d bit-widths in %.0fs",
                len(sens_docs), len(bit_list), time.time() - t0)

    # trivial proxies: if one of these predicts as well, STEP 1 is a heuristic
    proxies = {
        "doc_tokens": np.array([sum(sl_te[i]) for i in sens_docs], float),
        "n_sentences": np.array([len(sents_te[i][: args.max_sent])
                                 for i in sens_docs], float),
        "score_spread": np.array([s.max() - s.min() if len(s) > 1 else 0.0
                                  for s in fp_scores], float),
    }

    F1: Dict[str, dict] = {}
    F2: Dict[str, dict] = {}
    frag: Dict[int, np.ndarray] = {}
    for b in bit_list:
        per_sent_rho = float(np.nanmean(
            [spearman(p, m) for p, m in zip(pred[b], meas[b]) if len(p) > 2]))
        dp = np.array([p.mean() for p in pred[b]])
        dm = np.array([m.mean() for m in meas[b]])
        F1[f"int{b}"] = {
            "per_sentence_rho": per_sent_rho,
            "per_document_rho": spearman(dp, dm),
            "pred_mean": float(dp.mean()), "measured_mean": float(dm.mean()),
            "overprediction_ratio": float(dp.mean() / max(dm.mean(), 1e-12)),
            "stochastic_rounding_sd": float(np.mean(sr_sd[b])),
            "proxy_rho": {k: spearman(v, dm) for k, v in proxies.items()},
        }
        margins = np.array([boundary_margin(fp_scores[j], sl_te[i][:len(fp_scores[j])],
                                            bud_te[i])
                            for j, i in enumerate(sens_docs)])
        sig = dp
        fr = fragile_mask(margins, sig)
        frag[b] = fr
        finite = np.isfinite(margins)
        F2[f"int{b}"] = {
            "fragile_pct": 100.0 * float(fr.mean()),
            "margin_median": float(np.median(margins[finite])) if finite.any() else None,
            "sigma_median": float(np.median(sig)),
            "margin_over_sigma_median": float(np.median(margins[finite] /
                                                        np.maximum(sig[finite], 1e-12)))
            if finite.any() else None,
        }
        LOGGER.info("  INT%d: rho(sent)=%.3f rho(doc)=%.3f overpredict=%.2fx | "
                    "fragile %.1f%%", b, per_sent_rho, F1[f"int{b}"]["per_document_rho"],
                    F1[f"int{b}"]["overprediction_ratio"], F2[f"int{b}"]["fragile_pct"])

    # ---- F3: does fragility predict where accuracy is actually lost? -------
    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    sc_te_full = []
    for i in range(len(test)):
        d = sents_te[i][: args.max_sent]
        enc = etok(d, padding=True, truncation=True, max_length=args.sent_len,
                   return_tensors="pt").to(device)
        with torch.no_grad():
            s = scorer(enc["input_ids"], enc["attention_mask"]).float().cpu().numpy()
        if len(sents_te[i]) > len(s):
            s = np.concatenate([s, np.full(len(sents_te[i]) - len(s), s.min() - 1)])
        sc_te_full.append(s.astype(np.float64))
    sc_tr_full = []
    for i in range(len(train)):
        d = sents_tr[i][: args.max_sent]
        enc = etok(d, padding=True, truncation=True, max_length=args.sent_len,
                   return_tensors="pt").to(device)
        with torch.no_grad():
            s = scorer(enc["input_ids"], enc["attention_mask"]).float().cpu().numpy()
        if len(sents_tr[i]) > len(s):
            s = np.concatenate([s, np.full(len(sents_tr[i]) - len(s), s.min() - 1)])
        sc_tr_full.append(s.astype(np.float64))

    sel_tr = [select_by_score(sc_tr_full[i], sl_tr[i], bud_tr[i])
              for i in range(len(train))]
    spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                     max_len=args.max_len, seed=args.seed)
    lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")
    student, stk, _ = train_arm(args.student, spec, train,
                                [join(e, k) for e, k in zip(train, sel_tr)],
                                ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                meta["n_labels"], device, ml, lcfg)

    sel_fp = [select_by_score(sc_te_full[i], sl_te[i], bud_te[i])
              for i in range(len(test))]
    y = [e.label for e in test]
    fp_correct = evaluate(student, stk, [join(e, k) for e, k in zip(test, sel_fp)],
                          y, device, ml, args.max_len)
    fp_pred = None

    @torch.no_grad()
    def per_doc_correct(texts):
        import torch.nn.functional as F
        out = []
        for i in range(0, len(texts), 32):
            enc = stk(list(texts[i:i + 32]), padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt").to(device)
            z = student(**enc).logits.float()
            out.append(z.argmax(-1).cpu().numpy())
        p = np.concatenate(out)
        return (p == np.asarray(y)).astype(float)

    base_ok = per_doc_correct([join(e, k) for e, k in zip(test, sel_fp)])
    F3: Dict[str, dict] = {}
    for b in bit_list:
        qs = []
        for i in range(len(test)):
            d = sents_te[i][: args.max_sent]
            enc = etok(d, padding=True, truncation=True, max_length=args.sent_len,
                       return_tensors="pt").to(device)
            with torch.no_grad():
                s = scorer.forward_quant(enc["input_ids"], enc["attention_mask"],
                                         b).float().cpu().numpy()
            if len(sents_te[i]) > len(s):
                s = np.concatenate([s, np.full(len(sents_te[i]) - len(s), s.min() - 1)])
            qs.append(s.astype(np.float64))
        sel_q = [select_by_score(qs[i], sl_te[i], bud_te[i]) for i in range(len(test))]
        q_ok = per_doc_correct([join(e, k) for e, k in zip(test, sel_q)])
        fr = frag[b]
        idx = np.array(sens_docs)
        m_fr, m_ro = idx[fr], idx[~fr]
        row = {
            "overall_delta": 100.0 * float(q_ok.mean() - base_ok.mean()),
            "fragile_n": int(len(m_fr)), "robust_n": int(len(m_ro)),
            "fragile_delta": 100.0 * float(q_ok[m_fr].mean() - base_ok[m_fr].mean())
            if len(m_fr) else None,
            "robust_delta": 100.0 * float(q_ok[m_ro].mean() - base_ok[m_ro].mean())
            if len(m_ro) else None,
            "same_subset_pct": 100.0 * float(np.mean(
                [set(sel_q[i]) == set(sel_fp[i]) for i in range(len(test))])),
        }
        if row["fragile_delta"] is not None and row["robust_delta"] is not None:
            row["fragile_minus_robust"] = row["fragile_delta"] - row["robust_delta"]
        F3[f"int{b}"] = row
        LOGGER.info("  F3 INT%d: overall %+.2f | fragile(n=%d) %s | robust(n=%d) %s "
                    "| same-subset %.1f%%", b, row["overall_delta"], row["fragile_n"],
                    f"{row['fragile_delta']:+.2f}" if row["fragile_delta"] is not None else "—",
                    row["robust_n"],
                    f"{row['robust_delta']:+.2f}" if row["robust_delta"] is not None else "—",
                    row["same_subset_pct"])

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}"
                       f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "fp_accuracy": 100 * fp_correct["accuracy"],
               "F1_sensitivity_fidelity": F1, "F2_fragility_selectivity": F2,
               "F3_fragility_predicts_harm": F3}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
