"""SIKD gate: does subset-consistency close the gap PruneDiff did not?

Everything upstream says the selected set is underdetermined — quantization
reshuffles it to 16% overlap at no accuracy cost, a 0.59-overlap configuration
beat the reference, and no selection rule beats reading the whole document. So
this stops trying to select correctly and asks the student to be invariant to
which admissible subset it is handed.

The loss adds exactly one term to what the repository already has::

    L = L_task + λ1 · D(p(y|S), p(y|D))  + λ2 · D(p(y|S_a), p(y|S_b))
                 └─ PruneDiff, existing ─┘  └──── the only new part ────┘

Arms, chosen so a positive result is attributable:

  ``unpruned``   reads the whole document. The ceiling the gap is measured to.
  ``prune_kd``   one subset per document, task + KD + PruneDiff. The current
                 method, and the baseline SIKD must beat.
  ``multiview``  **the control.** Two subsets per document, both supervised by
                 task + KD + PruneDiff, no consistency term. SIKD sees twice
                 the views, so without this arm a gain cannot be told apart
                 from data augmentation.
  ``sikd``       ``multiview`` plus the consistency term. The method.
  ``sikd_only``  consistency without the PruneDiff anchor, to see whether the
                 new term needs the old one.

Test-time metrics, since "invariance" is a claim about more than one input:

  * accuracy on the reference (score-ordered) subset;
  * accuracy on a *different* admissible subset at the same budget;
  * accuracy on the subset a quantized encoder picks — the naturally occurring
    "different subset" case;
  * cross-subset prediction disagreement (JS), the quantity being optimised;
  * the gap to ``unpruned``, which is what the method exists to close.

Usage::

    python experiments/run_sikd.py --dataset imdb --ratio 0.3 --seed 42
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
from cspkd.losses import hard_loss, kd_loss                      # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.sikd import (                                         # noqa: E402
    SIKDConfig, full_to_subset, sample_views, subset_consistency,
    subset_diversity,
)
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import evaluate                               # noqa: E402
from experiments.gate_quant_selection import (                   # noqa: E402
    centrality_scores, fake_quantize_, select_by_score, sentence_embeddings,
)

LOGGER = setup_logging()

# The gate found the SIKD consistency term adds nothing over `multiview`, but
# `multiview` itself beat both `prune_kd` and reading the whole document. That
# result has two confounds, and these arms exist to separate them:
#
#   * **compute** — two views means two forward/backward passes per step, so
#     `multiview` sees twice the gradient signal. `prune_kd_2x` gives the
#     single-view baseline the same budget in epochs instead.
#   * **diversity** — `multiview_dup` feeds the *same* subset twice. If it wins
#     too, the effect is extra compute or a doubled effective batch, not the
#     fact that the subsets differ.
#
# `resample` is the interesting cheap arm: one view per step, but a freshly
# sampled subset each epoch. Same compute as `prune_kd`, diverse subsets over
# training. If it matches `multiview`, the benefit is diversity and it is free.
#
# fields: n_views, lam_full, lam_cons, use_full, epoch_mult, resample, duplicate
ARMS: Dict[str, dict] = {
    "unpruned":      dict(nv=1, lf=0.0, lc=0.0, full=True),
    "prune_kd":      dict(nv=1, lf=1.0, lc=0.0),
    "prune_kd_2x":   dict(nv=1, lf=1.0, lc=0.0, epoch_mult=2),
    "resample":      dict(nv=1, lf=1.0, lc=0.0, resample=True),
    "multiview":     dict(nv=2, lf=1.0, lc=0.0),
    "multiview_dup": dict(nv=2, lf=1.0, lc=0.0, duplicate=True),
    "multiview3":    dict(nv=3, lf=1.0, lc=0.0),
    "sikd":          dict(nv=2, lf=1.0, lc=1.0),
    "sikd_only":     dict(nv=2, lf=0.0, lc=1.0),
}


def train_student(student_id, epoch_views, labels, teacher_probs, ml, n_labels,
                  cfg: SIKDConfig, device, epochs, lr, bs, max_len, seed,
                  lam_full, lam_cons):
    """One student, supervised on the view set this arm supplies each epoch.

    ``epoch_views[e]`` is the list of views used in epoch ``e``; arms that do
    not resample simply repeat the same entry, which keeps the training loop
    identical across arms so the comparison is not confounded by the code path.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(student_id)
    kw = dict(num_labels=n_labels)
    if ml:
        kw["problem_type"] = "multi_label_classification"
    model = AutoModelForSequenceClassification.from_pretrained(student_id, **kw)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n = len(labels)
    rng = np.random.default_rng(seed)
    yt = torch.tensor(np.asarray(labels))
    yt = yt.float() if ml else yt.long()
    tp = torch.from_numpy(np.asarray(teacher_probs)).float()

    for ep in range(epochs):
        texts_views = epoch_views[min(ep, len(epoch_views) - 1)]
        idx = rng.permutation(n)
        tot, nb, agg = 0.0, 0, {"task": 0.0, "kd": 0.0, "pd": 0.0, "cons": 0.0}
        for b0 in range(0, n, bs):
            b = idx[b0:b0 + bs]
            y = yt[b].to(device)
            anchor = tp[b].to(device)
            logits = []
            for v in texts_views:
                enc = tok([v[i] for i in b], padding=True, truncation=True,
                          max_length=max_len, return_tensors="pt").to(device)
                logits.append(model(**enc).logits.float())

            loss = logits[0].sum() * 0.0
            l_task = sum(hard_loss(z, y, ml) for z in logits) / len(logits)
            l_kd = sum(kd_loss(z, anchor, 1.0, ml) for z in logits) / len(logits)
            loss = loss + l_task + l_kd
            agg["task"] += float(l_task); agg["kd"] += float(l_kd)
            if lam_full:
                l_pd = sum(full_to_subset(z, anchor, cfg) for z in logits) / len(logits)
                loss = loss + lam_full * l_pd; agg["pd"] += float(l_pd)
            if lam_cons and len(logits) > 1:
                l_c = subset_consistency(logits[0], logits[1], cfg)
                loss = loss + lam_cons * l_c; agg["cons"] += float(l_c)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1
        LOGGER.info("    epoch %d/%d loss=%.4f %s", ep + 1, epochs, tot / max(nb, 1),
                    " ".join(f"{k}={v/max(nb,1):.4f}" for k, v in agg.items() if v))
    model.eval()
    return model, tok


@torch.no_grad()
def cross_subset_js(model, tok, ta, tb, device, ml, max_len, bs=32) -> float:
    """How differently the student answers on two subsets of the same document."""
    out = []
    for i in range(0, len(ta), bs):
        ps = []
        for t in (ta, tb):
            enc = tok(list(t[i:i + bs]), padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(device)
            z = model(**enc).logits.float()
            ps.append(torch.sigmoid(z) if ml else F.softmax(z, -1))
        m = 0.5 * (ps[0] + ps[1])
        kl = lambda a, b: (a * ((a + 1e-8).log() - (b + 1e-8).log())).sum(-1)
        out.append((0.5 * kl(ps[0], m) + 0.5 * kl(ps[1], m)).cpu().numpy())
    return float(np.concatenate(out).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--temp", type=float, default=0.5,
                    help="Gumbel spread when sampling views; 0 = deterministic")
    ap.add_argument("--arms", default="unpruned,prune_kd,prune_kd_2x,resample,"
                                      "multiview,multiview_dup,multiview3,sikd")
    ap.add_argument("--lam-cons", type=float, default=1.0)
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--emb-len", type=int, default=128)
    ap.add_argument("--eval-bits", type=int, default=4)
    ap.add_argument("--run-index", type=int, default=0,
                    help="M0: vary training nondeterminism only; data, views "
                         "and selection are held fixed by --seed")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/sikd")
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
    LOGGER.info("teachers ready")

    from transformers import AutoModel, AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]
    bud_tr = [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
              for l in sl_tr]
    bud_te = [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
              for l in sl_te]

    base = AutoModel.from_pretrained(args.encoder).to(device).eval()
    emb_tr = [sentence_embeddings(base, etok, e.sentences, device, args.emb_len)
              for e in train]
    emb_te = [sentence_embeddings(base, etok, e.sentences, device, args.emb_len)
              for e in test]
    base.to("cpu"); torch.cuda.empty_cache()

    # the scores that define which subsets are *admissible*: the evidence head,
    # since that is the selector the rest of this project settled on
    def evidence_of(cache, examples, ens):
        ev = []
        for i in range(len(examples)):
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, cache.sent_logits[i], axes=(0, 0))
            ev.append(sentence_evidence(fused, ens.probs[i].numpy(), multilabel=ml))
        return ev
    ev_tr = evidence_of(ctr, train, ens_tr)
    extras = lambda E, L: [(np.arange(e.shape[0]) / max(e.shape[0] - 1, 1),
                            np.asarray(l, float), centrality_scores(e, gcfg))
                           for e, l in zip(E, L)]
    head = fit_rank_head(emb_tr, ev_tr, extras(emb_tr, sl_tr), epochs=20,
                         seed=args.seed)
    LOGGER.info("selector rank rho=%.3f", head.val_rho)

    def scores_of(E, L):
        out = []
        for e, l in zip(E, L):
            n = e.shape[0]
            out.append(head.score(e, pos=np.arange(n) / max(n - 1, 1),
                                  length=np.asarray(l, float),
                                  centrality=centrality_scores(e, gcfg)))
        return out
    sc_tr, sc_te = scores_of(emb_tr, sl_tr), scores_of(emb_te, sl_te)

    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    rng = np.random.default_rng(args.seed)

    # --- training views ----------------------------------------------------
    # A pool wide enough for the widest arm and deep enough for `resample` to
    # draw a fresh subset every epoch. Drawing them all here, from one rng,
    # keeps the arms comparable: `multiview` and `resample` see subsets from
    # the same distribution, they just consume them differently.
    max_v = max(a.get("nv", 1) for a in ARMS.values())
    pool_depth = max_v * args.epochs * 2
    pool, div = [], []
    for i in range(len(train)):
        vs = sample_views(sc_tr[i], sl_tr[i], bud_tr[i], rng, args.temp,
                          n=pool_depth)
        div.append(subset_diversity(vs[:2]))
        pool.append([join(train[i], v) for v in vs])
    texts_full_tr = [e.text for e in train]
    LOGGER.info("training views: mean Jaccard distance %.3f "
                "(0 = the two views are identical)", float(np.mean(div)))

    def build_epoch_views(spec) -> List[List[List[str]]]:
        """The view set each epoch supplies, per arm."""
        if spec.get("full"):
            return [[texts_full_tr]]
        nv = spec.get("nv", 1)
        eps = args.epochs * spec.get("epoch_mult", 1)
        out = []
        for e in range(eps):
            if spec.get("duplicate"):
                # same subset twice: isolates compute / effective batch from
                # the fact that the two subsets differ
                k = [0] * nv
            elif spec.get("resample"):
                k = [e % pool_depth]
            else:
                k = list(range(nv))
            out.append([[pool[i][j] for i in range(len(train))] for j in k])
        return out

    # --- test conditions ---------------------------------------------------
    ref_te = [select_by_score(sc_te[i], sl_te[i], bud_te[i])
              for i in range(len(test))]
    alt_rng = np.random.default_rng(args.seed + 7)
    alt_te = [sample_views(sc_te[i], sl_te[i], bud_te[i], alt_rng, args.temp,
                           n=1)[0] for i in range(len(test))]
    qm = AutoModel.from_pretrained(args.encoder).to(device).eval()
    fake_quantize_(qm, args.eval_bits)
    emb_q = [sentence_embeddings(qm, etok, e.sentences, device, args.emb_len)
             for e in test]
    qm.to("cpu"); del qm; torch.cuda.empty_cache()
    sc_q = scores_of(emb_q, sl_te)
    q_te = [select_by_score(sc_q[i], sl_te[i], bud_te[i]) for i in range(len(test))]

    conds = {
        "reference": [join(e, k) for e, k in zip(test, ref_te)],
        "alt_subset": [join(e, k) for e, k in zip(test, alt_te)],
        f"int{args.eval_bits}_subset": [join(e, k) for e, k in zip(test, q_te)],
        "full_document": [e.text for e in test],
    }
    overlap = float(np.mean([len(set(ref_te[i]) & set(alt_te[i])) /
                             max(len(set(ref_te[i]) | set(alt_te[i])), 1)
                             for i in range(len(test))]))
    tok_full = float(np.mean([len(stok(t)["input_ids"])
                              for t in conds["full_document"]]))
    LOGGER.info("test: reference vs alt-subset Jaccard overlap %.3f", overlap)

    y_te = [e.label for e in test]
    results: Dict[str, dict] = {}
    for arm in [a.strip() for a in args.arms.split(",")]:
        spec = ARMS[arm]
        lam_full, lam_cons = spec.get("lf", 0.0), spec.get("lc", 0.0) * args.lam_cons
        cfg = SIKDConfig(lam_full=lam_full, lam_cons=lam_cons, multilabel=ml)
        ev = build_epoch_views(spec)
        eps = args.epochs * spec.get("epoch_mult", 1)
        # forward/backward passes per document, so compute is comparable
        # across arms rather than assumed equal
        passes = eps * len(ev[0])
        LOGGER.info("[%s] %d view(s)/step, %d epochs, %d passes/doc, "
                    "lam_full=%.2f lam_cons=%.2f", arm, len(ev[0]), eps, passes,
                    lam_full, lam_cons)
        t0 = time.time()
        model, tk = train_student(args.student, ev,
                                  [e.label for e in train], ens_tr.probs.numpy(),
                                  ml, meta["n_labels"], cfg, device, eps,
                                  args.lr, args.bs, args.max_len,
                                  args.seed + 10000 * args.run_index,
                                  lam_full, lam_cons)
        row = {}
        for cname, txt in conds.items():
            m = evaluate(model, tk, txt, y_te, device, ml, args.max_len)
            m.pop("probs", None)
            tp = float(np.mean([len(stok(t)["input_ids"]) for t in txt]))
            row[cname] = {**m, "tokens": tp,
                          "token_retention_pct": 100.0 * tp / max(tok_full, 1e-9)}
        row["cross_subset_js"] = cross_subset_js(
            model, tk, conds["reference"], conds["alt_subset"], device, ml,
            args.max_len)
        row["subset_spread"] = float(np.std(
            [100 * row[c]["accuracy"] for c in
             ("reference", "alt_subset", f"int{args.eval_bits}_subset")]))
        row["train_passes_per_doc"] = passes
        results[arm] = row
        LOGGER.info("  [%s] ref=%.2f alt=%.2f int%d=%.2f full=%.2f | "
                    "JS=%.4f spread=%.2f (%.0fs)", arm,
                    100 * row["reference"]["accuracy"],
                    100 * row["alt_subset"]["accuracy"], args.eval_bits,
                    100 * row[f"int{args.eval_bits}_subset"]["accuracy"],
                    100 * row["full_document"]["accuracy"],
                    row["cross_subset_js"], row["subset_spread"],
                    time.time() - t0)
        model.to("cpu"); del model; torch.cuda.empty_cache()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}"
                       f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "selector_rho": head.val_rho,
               "train_view_diversity": float(np.mean(div)),
               "test_ref_alt_overlap": overlap, "arms": results}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
