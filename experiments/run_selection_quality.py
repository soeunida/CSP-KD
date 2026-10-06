"""E7 — Is the teacher's evidence score real, and how faithfully is it copied?

Complements `run_evidence_selector.py` (which measures downstream accuracy) by
answering the two questions accuracy alone cannot separate. It trains **no
student**, so it is cheap and runs alongside the accuracy sweep.

**Is the teacher score real?** (revision item 12)
The whole programme rests on the teacher's per-sentence evidence score being a
measurement of evidence rather than an artefact of the scoring formula. The
direct test is leave-one-sentence-out: delete sentence i, re-run the teacher
ensemble, and see how much the gold-class probability drops. If the evidence
score predicts that drop, it measures evidence. If it does not, every selector
trained against it is fitting noise, and a high rank correlation with the target
means nothing.

Also reported: agreement between *individual* teachers' evidence rankings. If
two teachers disagree about which sentence carries the label, the distillation
target is unstable and a single-teacher score should not be the target at all.

**How faithfully does the learned head copy it?** (revision item 3)
Global rank correlation is the wrong summary: selection only reads the top of
the ranking, so a Spearman of 0.98 is compatible with getting the top-1 sentence
wrong on a third of documents. Reported instead at the budget that is actually
used: Overlap@k, token-budget overlap, top-1 agreement, pairwise accuracy,
NDCG@k and Recall@k.

**Is it just learning position?** (revision item 5)
Position is a strong evidence prior in real corpora, so a scorer that uses it is
not cheating — but a scorer that has *only* learned it is a lead baseline with
extra steps. Reported: overlap of each selection with the lead baseline, the
position distribution of what teacher and head select, and the head's ranking
fidelity when the position feature is destroyed by shuffling.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cspkd.config import GraphConfig  # noqa: E402
from cspkd.data import load_dataset_split  # noqa: E402
from cspkd.ensemble import fuse  # noqa: E402
from cspkd.evidence_head import fit_evidence_head, fit_rank_head  # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph  # noqa: E402
from cspkd.salience import sentence_evidence  # noqa: E402
from cspkd.teachers import build_teacher_cache, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402


# --------------------------------------------------------------------------
# Ranking-fidelity metrics
# --------------------------------------------------------------------------
def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(-x, kind="stable")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = _rank(a), _rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else None


def pairwise_accuracy(t: np.ndarray, p: np.ndarray, margin: float = 0.0):
    """Fraction of teacher-ordered pairs the head orders the same way.

    `margin` drops pairs the teacher barely separates: those carry no signal and
    counting them makes the number look like a coin flip on flat documents.
    """
    n = len(t)
    if n < 2:
        return None, 0
    ok = tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = t[i] - t[j]
            if abs(d) <= margin:
                continue
            tot += 1
            ok += int(np.sign(d) == np.sign(p[i] - p[j]))
    return (ok / tot if tot else None), tot


def ndcg_at_k(t: np.ndarray, p: np.ndarray, k: int) -> float | None:
    if len(t) < 2:
        return None
    rel = t - t.min()
    if rel.max() <= 0:
        return None
    rel = rel / rel.max()
    disc = lambda idx: sum(rel[i] / np.log2(r + 2) for r, i in enumerate(idx[:k]))  # noqa: E731
    dcg = disc(np.argsort(-p, kind="stable"))
    idcg = disc(np.argsort(-rel, kind="stable"))
    return float(dcg / idcg) if idcg > 0 else None


def overlap_at_k(a_idx, b_idx) -> float:
    a, b = set(a_idx), set(b_idx)
    return len(a & b) / max(1, len(a))


def take_to_budget(order, sent_tokens, budget):
    if not order:
        return []
    kept, used = [], 0
    for i in order:
        t = sent_tokens[i]
        if kept and used + t > budget:
            continue
        kept.append(i)
        used += t
    return sorted(kept)


# --------------------------------------------------------------------------
def leave_one_out_importance(models, examples, ens_probs, device, max_len, n_docs):
    """ΔNLL of the gold class when each sentence is deleted, per document.

    This is the ground truth the evidence score is supposed to approximate: how
    much the teacher's belief in the correct label depends on that sentence.
    """
    # Move each teacher onto the GPU once. Doing it inside the document loop
    # costs a full 110M-parameter host<->device copy per document per teacher —
    # hundreds of transfers that dwarf the forward passes they bracket.
    for model, _ in models:
        model.to(device)
    out = []
    try:
        for d, ex in enumerate(examples[:n_docs]):
            n = len(ex.sentences)
            if n < 2:
                out.append(None)
                continue
            variants = [" ".join(s for j, s in enumerate(ex.sentences) if j != i)
                        for i in range(n)]
            drops = np.zeros(n)
            for model, tok in models:
                lg = predict_logits(model, tok, variants, device, max_len=max_len)
                p = torch.softmax(torch.from_numpy(lg).float(), -1).numpy()
                base = float(ens_probs[d][ex.label])
                drops += base - p[:, ex.label]
            out.append(drops / len(models))
            if (d + 1) % 25 == 0:
                LOGGER.info("  leave-one-out %d/%d docs", d + 1, min(n_docs, len(examples)))
    finally:
        for model, _ in models:
            model.to("cpu")
        torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--evidence-head", default="rank", choices=["ridge", "rank"])
    ap.add_argument("--evidence-mode", default="support")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--loo-docs", type=int, default=120)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--outdir", default="results/parallel/e7_selection_quality")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.outdir / f"{args.dataset}__r{args.ratio}__{args.evidence_head}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from transformers import AutoTokenizer

    tids = [t.strip() for t in args.teachers.split(",")]
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    ml = meta["multilabel"]

    pool = train
    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]

    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"], device, ml,
                                       epochs=args.teacher_epochs, max_len=args.max_len,
                                       seed=args.seed, with_sentence_logits=True)
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, ml,
                                 epochs=args.teacher_epochs, max_len=args.max_len,
                                 seed=args.seed, models=handles, with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)
    LOGGER.info("scoring evidence")

    gcfg = GraphConfig(budget="global")

    def evidence_for(cache, examples, teacher: int | None = None):
        """Fused evidence, or one teacher's own evidence when `teacher` is given."""
        ens = fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=ml)
        out = []
        for i, ex in enumerate(examples):
            sl = cache.sent_logits[i]
            if teacher is None:
                w = ens.weights[i].numpy()
                fused = np.tensordot(w, sl, axes=(0, 0))
                probs = ens.probs[i].numpy()
            else:
                fused = sl[teacher]
                probs = torch.softmax(
                    torch.from_numpy(cache.logits[i, teacher]).float(), -1).numpy()
            out.append(sentence_evidence(fused, probs, mode=args.evidence_mode, multilabel=ml))
        return out, ens

    ev_tr, _ = evidence_for(ctr, train)
    LOGGER.info('train evidence done')
    ev_te, ens_te = evidence_for(cte, test)
    per_teacher_te = [evidence_for(cte, test, teacher=m)[0] for m in range(len(tids))]

    from experiments.run_evidence_selector import lightweight_embeddings  # noqa: E402

    LOGGER.info('embedding %d train + %d test docs', len(train), len(test))
    emb_tr = lightweight_embeddings(train, args.encoder, device)
    emb_te = lightweight_embeddings(test, args.encoder, device)

    stok = AutoTokenizer.from_pretrained(args.student)
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]

    def extras_for(embs, lens):
        out = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            pos = np.arange(n) / max(n - 1, 1)
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            out.append((pos, np.asarray(ln, float),
                        np.array([pr.get(i, 0.0) for i in range(n)])))
        return out

    if args.evidence_head == "rank":
        LOGGER.info('building structural features + fitting rank head')
        ex_tr, ex_te = extras_for(emb_tr, sl_tr), extras_for(emb_te, sl_te)
        head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)
        head_quality = float(head.val_rho)
        score = lambda i: head.score(emb_te[i], *ex_te[i])  # noqa: E731
    else:
        head = fit_evidence_head(emb_tr, ev_tr)
        head_quality = float(head.r2)
        score = lambda i: head.score(emb_te[i])  # noqa: E731

    # ---------------- ranking fidelity at the budget actually used -----------
    rows = {k: [] for k in ("spearman", "pairwise", "ndcg", "overlap", "tok_overlap",
                            "top1", "recall", "lead_overlap_head", "lead_overlap_teacher",
                            "pos_teacher", "pos_head", "shuffled_spearman")}
    rng = np.random.default_rng(args.seed)
    for i, ex in enumerate(test):
        if (i + 1) % 100 == 0:
            LOGGER.info("  fidelity %d/%d docs", i + 1, len(test))
        n = len(ex.sentences)
        if n < 3:
            continue
        t, p = np.asarray(ev_te[i], float), np.asarray(score(i), float)
        budget = int(round(args.ratio * sum(sl_te[i])))
        kt = take_to_budget(list(np.argsort(-t, kind="stable")), sl_te[i], budget)
        kp = take_to_budget(list(np.argsort(-p, kind="stable")), sl_te[i], budget)
        kl = take_to_budget(list(range(n)), sl_te[i], budget)
        k = max(1, len(kt))

        rows["spearman"].append(spearman(t, p))
        pa, _ = pairwise_accuracy(t, p, args.margin)
        rows["pairwise"].append(pa)
        rows["ndcg"].append(ndcg_at_k(t, p, k))
        rows["overlap"].append(overlap_at_k(kt, kp))
        rows["tok_overlap"].append(
            sum(sl_te[i][j] for j in set(kt) & set(kp)) / max(1, sum(sl_te[i][j] for j in kt)))
        rows["top1"].append(float(int(np.argmax(t)) == int(np.argmax(p))))
        rows["recall"].append(len(set(kt) & set(kp)) / max(1, len(kt)))
        rows["lead_overlap_head"].append(overlap_at_k(kl, kp))
        rows["lead_overlap_teacher"].append(overlap_at_k(kl, kt))
        rows["pos_teacher"].extend([j / max(n - 1, 1) for j in kt])
        rows["pos_head"].extend([j / max(n - 1, 1) for j in kp])
        # position destroyed: does the head still rank like the teacher?
        if args.evidence_head == "rank":
            pos, ln, pr = ex_te[i]
            sh = rng.permutation(n)
            p_sh = head.score(emb_te[i], pos[sh], ln, pr)
            rows["shuffled_spearman"].append(spearman(t, np.asarray(p_sh, float)))

    def agg(key):
        v = [x for x in rows[key] if x is not None]
        return dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else None,
                    n=len(v)) if v else None

    # ---------------- do individual teachers agree? --------------------------
    teacher_agreement = None
    if len(tids) > 1:
        ag = []
        for i, ex in enumerate(test):
            if len(ex.sentences) < 3:
                continue
            budget = int(round(args.ratio * sum(sl_te[i])))
            sets = [set(take_to_budget(list(np.argsort(-np.asarray(pt[i], float), kind="stable")),
                                       sl_te[i], budget)) for pt in per_teacher_te]
            pairs = [len(a & b) / max(1, len(a)) for x, a in enumerate(sets)
                     for b in sets[x + 1:]]
            if pairs:
                ag.append(float(np.mean(pairs)))
        teacher_agreement = dict(mean=float(np.mean(ag)),
                                 std=float(np.std(ag, ddof=1)) if len(ag) > 1 else None, n=len(ag))

    # ---------------- is the evidence score measuring evidence? --------------
    LOGGER.info("leave-one-sentence-out on %d docs", args.loo_docs)
    loo = leave_one_out_importance(handles, test, ens_te.probs.numpy(), device,
                                   args.max_len, args.loo_docs)
    loo_rho, loo_top1 = [], []
    for i, d in enumerate(loo):
        if d is None:
            continue
        t = np.asarray(ev_te[i], float)
        r = spearman(d, t)
        if r is not None:
            loo_rho.append(r)
        loo_top1.append(float(int(np.argmax(d)) == int(np.argmax(t))))

    result = dict(
        dataset=args.dataset, seed=args.seed, ratio=args.ratio, teachers=tids,
        evidence_head=args.evidence_head, evidence_mode=args.evidence_mode,
        head_quality=head_quality, n_test=len(test), margin=args.margin,
        fidelity={k: agg(k) for k in ("spearman", "pairwise", "ndcg", "overlap",
                                      "tok_overlap", "top1", "recall",
                                      "shuffled_spearman")},
        position=dict(teacher_mean=float(np.mean(rows["pos_teacher"])) if rows["pos_teacher"] else None,
                      head_mean=float(np.mean(rows["pos_head"])) if rows["pos_head"] else None,
                      lead_overlap_head=agg("lead_overlap_head"),
                      lead_overlap_teacher=agg("lead_overlap_teacher")),
        teacher_agreement_at_budget=teacher_agreement,
        evidence_validity=dict(
            loo_spearman_mean=float(np.mean(loo_rho)) if loo_rho else None,
            loo_spearman_std=float(np.std(loo_rho, ddof=1)) if len(loo_rho) > 1 else None,
            loo_top1_agreement=float(np.mean(loo_top1)) if loo_top1 else None,
            n_docs=len(loo_rho)),
        runtime_s=round(time.time() - t0, 1),
    )
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
