"""E23 — Harmful flips: can the damaging ones be told apart, and by what?

Gate 1 (§16) is the reason this question exists: quantisation changes the
selected subset for 45-65% of documents, and accuracy barely moves. So most
flips are **benign** — a different subset that classifies the same. Any method
that intervenes on flips is therefore spending its budget mostly on documents
that did not need it, which is the most likely reason the interventions tested
so far (stability training §13, margin-adaptive budgets §15, sensitivity-gated
intervention §24) all lost to doing nothing.

The refinement is to target only the flips that hurt. That needs two things,
and this measures both:

**1. A harmful-flip label.** A flip is harmful when the student, reading the
quantised subset, gets the document wrong where the full-precision subset got it
right. Benign flips (both right, both wrong, or wrong→right) are separated out,
because lumping them together is what makes the flip rate look alarming.

**2. A predictor that finds them.** Compared, all computable before quantising
except where noted:

  ``Q_grad``     gradient sensitivity — FAQD's estimator. §24 measured its
                 correlation with the observed shift at +0.15 and its flip AUC
                 *below* the margin's, so it starts from a weak prior.
  ``Q_sampled``  the same quantity estimated by sampling stochastic-rounding
                 noise and measuring the spread of the score directly. This is
                 the fix §24 proposed; it costs several forward passes but
                 measures the right thing instead of approximating it.
  ``C_margin``   decision margin / confidence — free, already computed.
  ``R_redund``   redundancy of the kept set: mean pairwise similarity among the
                 selected sentences. A redundant selection should survive a swap;
                 §19 showed redundancy is what runs out at tight budgets.
  ``n_sent``     sentence count — the baseline that beat Q_grad in §24 and is the
                 bar any estimator has to clear.

Reported as AUC for the **harmful** label specifically, alongside AUC for "any
flip". If a predictor separates flips but not harmful flips, targeting it cannot
help — which is the distinction the earlier experiments never made.
"""
from __future__ import annotations

import argparse
import copy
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
from cspkd.evidence_head import fit_rank_head  # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph  # noqa: E402
from cspkd.salience import sentence_evidence  # noqa: E402
from cspkd.teachers import build_teacher_cache, finetune, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402


def take_to_budget(order, sent_tokens, budget):
    if not order:
        return []
    kept, used = [], 0
    for i in order:
        if kept and used + sent_tokens[i] > budget:
            continue
        kept.append(i); used += sent_tokens[i]
    return sorted(kept)


def join(sentences, idx):
    return " ".join(sentences[i] for i in idx) if idx else " ".join(sentences)


def auc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="stable")
    ranks = np.empty(len(order), float); ranks[order] = np.arange(len(order)) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def quantize_(model, bits, stochastic=False, gen=None):
    """Fake-quantise in place; `stochastic` rounds up/down at random for sampling."""
    if bits <= 0:
        return model
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                w = m.weight.data
                qmax = 2 ** (bits - 1) - 1
                sc = w.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
                x = w / sc
                if stochastic:
                    fl = torch.floor(x)
                    r = torch.rand(x.shape, device=x.device, generator=gen)
                    q = fl + (r < (x - fl)).float()
                else:
                    q = torch.round(x)
                m.weight.copy_(torch.clamp(q, -qmax - 1, qmax) * sc)
    return model


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> np.ndarray:
    """Jensen-Shannon divergence, row-wise. Same form the concurrent session uses."""
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * ((a + 1e-8).log() - (b + 1e-8).log())).sum(-1)  # noqa: E731
    return (0.5 * kl(p, m) + 0.5 * kl(q, m)).numpy()


@torch.no_grad()
def teacher_probs(models, texts, device, max_len, bs=128):
    acc = None
    for model, tok in models:
        outs = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(device)
            outs.append(torch.softmax(model(**enc).logits.float(), -1).cpu())
        p = torch.cat(outs, 0) if outs else torch.zeros(0, 2)
        acc = p if acc is None else acc + p
    return acc / len(models)


def consequence_C(models, examples, kept, scores, device, max_len, band_w=1):
    """C(D) = max over boundary exchanges of JS(p_T(y|S), p_T(y|S^(j))).

    Swap the weakest kept sentence for the strongest rejected one and ask how far
    the teacher's decision moves. This is the quantity the concurrent session
    defined; reproducing it exactly is the point, because the gate is whether
    Q x C beats C alone and that only means something if C is the same C.
    """
    for m, _ in models:
        m.to(device)
    try:
        base_txt, exch, span = [], [], []
        for j, ex in enumerate(examples):
            k = kept[j]
            base_txt.append(" ".join(ex.sentences[i] for i in sorted(k))
                            or ex.sentences[0])
            ranked_in = sorted(k, key=lambda x: -scores[j][x])
            ranked_out = sorted([x for x in range(len(ex.sentences)) if x not in set(k)],
                                key=lambda x: -scores[j][x])
            start = len(exch)
            for w in range(band_w):
                if w < len(ranked_in) and w < len(ranked_out):
                    alt = (set(k) - {ranked_in[-(w + 1)]}) | {ranked_out[w]}
                    exch.append(" ".join(ex.sentences[i] for i in sorted(alt))
                                or ex.sentences[0])
            span.append((start, len(exch)))
        P_S = teacher_probs(models, base_txt, device, max_len)
        P_ex = (teacher_probs(models, exch, device, max_len) if exch
                else torch.zeros(0, P_S.shape[1]))
        C = np.zeros(len(examples))
        for j, (lo, hi) in enumerate(span):
            if hi > lo:
                C[j] = float(js_divergence(
                    P_ex[lo:hi], P_S[j].unsqueeze(0).expand(hi - lo, -1)).max())
        return C
    finally:
        for m, _ in models:
            m.to("cpu")
        torch.cuda.empty_cache()


def redundancy_of(emb, kept):
    """Mean pairwise cosine among the selected sentences."""
    if len(kept) < 2:
        return 0.0
    x = emb[kept]
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    s = x @ x.T
    iu = np.triu_indices(len(kept), 1)
    return float(s[iu].mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", default="4,3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--band-w", type=int, default=1,
                    help="boundary exchanges per document for C(D)")
    ap.add_argument("--samples", type=int, default=8,
                    help="stochastic-rounding draws for the sampled sensitivity")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--ft-encoder", action="store_true", default=True,
                    help="use the task-fine-tuned encoder adopted in the pipeline (stage 3a)")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    # AUROC on a rare positive needs positives. At the draft's test sizes W4 yields
    # 8-25 harmful documents, which is why the concurrent session's smoke returned
    # nan for every predictor: with zero positives the statistic is undefined, and
    # with a dozen it is unstable. W4 at ~3.3% needs ~1500 documents for 30+.
    ap.add_argument("--test-size", type=int, default=0,
                    help="override the benchmark's test size; 0 keeps the default")
    ap.add_argument("--outdir", default="results/parallel/e23_harmful_flip")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    ntag = f"__n{args.test_size}" if args.test_size > 0 else ""
    out = root / args.outdir / f"{args.dataset}__r{args.ratio}{ntag}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}"); return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    from cspkd.teachers import TextDS, collate, sentence_embeddings
    from torch.utils.data import DataLoader
    import torch.nn.functional as F

    tids = [t.strip() for t in args.teachers.split(",")]
    if args.test_size > 0:
        from cspkd.data import SPECS
        SPECS[args.dataset]["n_test"] = args.test_size
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if meta["multilabel"]:
        print("multilabel unsupported"); return 0
    LOGGER.info("test set: %d documents", len(test))
    pool = train
    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"], device, False,
                                       epochs=args.teacher_epochs, max_len=args.max_len,
                                       seed=args.seed, with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    ens = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=False)
    ev_tr = [sentence_evidence(np.tensordot(ens.weights[i].numpy(), ctr.sent_logits[i],
                                            axes=(0, 0)),
                               ens.probs[i].numpy(), multilabel=False)
             for i in range(len(train))]
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    # stage 3a: the pipeline's adopted encoder is task-fine-tuned
    if args.ft_encoder:
        LOGGER.info("fine-tuning the scoring encoder (pipeline stage 3a)")
        fm, ftok = finetune(args.encoder, train, meta["n_labels"], device,
                            epochs=args.teacher_epochs, max_len=args.max_len, seed=args.seed)
        base_enc = getattr(fm, "base_model", fm)
        etok = ftok
    else:
        base_enc = AutoModel.from_pretrained(args.encoder).to(device).eval()
        etok = AutoTokenizer.from_pretrained(args.encoder)

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]

    def embed(model, exs):
        return [sentence_embeddings(model, etok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
                for e in exs]

    emb_tr, emb_te = embed(base_enc, train), embed(base_enc, test)

    def extras(embs, lens):
        o = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            o.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                      np.array([pr.get(j, 0.0) for j in range(n)])))
        return o

    ex_tr, ex_te = extras(emb_tr, sl_tr), extras(emb_te, sl_te)
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)
    s_fp = [np.asarray(head.score(emb_te[i], *ex_te[i]), float) for i in range(len(test))]
    b_tr = [int(round(args.ratio * sum(s))) for s in sl_tr]
    b_te = [int(round(args.ratio * sum(s))) for s in sl_te]
    kept_fp = [take_to_budget(list(np.argsort(-s_fp[i], kind="stable")), sl_te[i], b_te[i])
               for i in range(len(test))]
    kept_tr = [take_to_budget(list(np.argsort(
        -np.asarray(head.score(emb_tr[i], *ex_tr[i]), float), kind="stable")),
        sl_tr[i], b_tr[i]) for i in range(len(train))]

    # student trained on the full-precision selections; the flip is a test-time event
    LOGGER.info("training the student on FP selections")
    set_seed(args.seed)
    stu = AutoModelForSequenceClassification.from_pretrained(
        args.student, num_labels=meta["n_labels"]).to(device)
    dl = DataLoader(TextDS([join(e.sentences, kept_tr[i]) for i, e in enumerate(train)],
                           [e.label for e in train], stok, args.max_len),
                    batch_size=args.bs, shuffle=True, collate_fn=collate(stok))
    opt = torch.optim.AdamW(stu.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1,
                                            total_iters=max(1, args.epochs * len(dl)))
    stu.train()
    for _ in range(args.epochs):
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            loss = F.cross_entropy(stu(**b).logits, b["labels"])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(stu.parameters(), 1.0)
            opt.step(); sch.step()
    stu.eval()
    y_te = np.asarray([e.label for e in test])
    pred_fp = predict_logits(stu, stok, [join(e.sentences, kept_fp[i])
                                         for i, e in enumerate(test)],
                             device, max_len=args.max_len).argmax(-1)

    # --- predictors computable before quantising -----------------------------
    def margin_of(i):
        s = set(kept_fp[i])
        rej = [j for j in range(len(s_fp[i])) if j not in s]
        if not kept_fp[i] or not rej:
            return np.inf
        return float(min(s_fp[i][j] for j in kept_fp[i]) - max(s_fp[i][j] for j in rej))

    C_margin = np.array([margin_of(i) for i in range(len(test))])
    LOGGER.info("consequence C(D): teacher on boundary exchanges")
    C_down = consequence_C(handles, test, kept_fp, s_fp, device, args.max_len,
                           band_w=args.band_w)
    R_redund = np.array([redundancy_of(emb_te[i], kept_fp[i]) for i in range(len(test))])
    n_sent = np.array([float(len(e.sentences)) for e in test])

    import torch.nn as nn
    st = {k: torch.as_tensor(v).float() for k, v in head.state.items()}
    mu, sg = torch.tensor(head.mu).float(), torch.tensor(head.sigma).float()

    def grad_norm(i):
        if emb_te[i].shape[0] < 2:
            return np.nan
        e = torch.tensor(emb_te[i], dtype=torch.float32, requires_grad=True)
        ex = torch.tensor(np.stack(ex_te[i], 1), dtype=torch.float32)
        x = (torch.cat([e, ex], 1) - mu) / sg
        h = torch.relu(nn.functional.linear(x, st["0.weight"], st["0.bias"]))
        s = nn.functional.linear(h, st["2.weight"], st["2.bias"]).squeeze(-1)
        g, = torch.autograd.grad(s.sum(), e)
        return float(g.norm(dim=1).max())

    Q_grad = np.array([grad_norm(i) for i in range(len(test))])

    cells = {}
    for bits in [int(b) for b in args.bits.split(",")]:
        # sampled sensitivity: spread of the score under stochastic rounding
        gen = torch.Generator(device=device).manual_seed(args.seed)
        draws = []
        for k in range(args.samples):
            qm = quantize_(copy.deepcopy(base_enc), bits, stochastic=True, gen=gen)
            eq = embed(qm, test)
            xq = extras(eq, sl_te)
            draws.append([np.asarray(head.score(eq[i], *xq[i]), float) for i in range(len(test))])
            del qm, eq; torch.cuda.empty_cache()
        Q_samp = np.array([float(np.mean(np.std(np.stack([d[i] for d in draws]), axis=0)))
                           if len(s_fp[i]) else np.nan for i in range(len(test))])

        # the deterministic quantised selection actually deployed
        qm = quantize_(copy.deepcopy(base_enc), bits)
        eq = embed(qm, test)
        xq = extras(eq, sl_te)
        s_q = [np.asarray(head.score(eq[i], *xq[i]), float) for i in range(len(test))]
        del qm, eq; torch.cuda.empty_cache()
        kept_q = [take_to_budget(list(np.argsort(-s_q[i], kind="stable")), sl_te[i], b_te[i])
                  for i in range(len(test))]
        pred_q = predict_logits(stu, stok, [join(e.sentences, kept_q[i])
                                            for i, e in enumerate(test)],
                                device, max_len=args.max_len).argmax(-1)

        flip = np.array([int(set(kept_q[i]) != set(kept_fp[i])) for i in range(len(test))])
        harmful = ((pred_fp == y_te) & (pred_q != y_te)).astype(int)
        helpful = ((pred_fp != y_te) & (pred_q == y_te)).astype(int)

        # products are formed on rank-normalised factors so one scale cannot
        # dominate the other, which is what makes Q x C a test of the
        # factorisation rather than of whichever factor has the larger range
        def rk(x):
            x = np.asarray(x, float)
            o = np.argsort(np.where(np.isfinite(x), x, -np.inf), kind="stable")
            r = np.empty(len(x)); r[o] = np.arange(len(x)) / max(len(x) - 1, 1)
            return r
        rQ, rC, rN = rk(Q_samp), rk(C_down), rk(n_sent)
        preds = {"Q_grad": Q_grad, "Q_sampled": Q_samp, "C_margin": -C_margin,
                 "R_redund": -R_redund, "n_sent": n_sent,
                 "C_downstream": C_down,
                 "Q_plus_C": rQ + rC, "Q_x_C": rQ * rC,
                 "n_sent_x_C": rN * rC}
        cells[str(bits)] = dict(
            flip_rate=float(flip.mean()),
            harmful_rate=float(harmful.mean()),
            helpful_rate=float(helpful.mean()),
            harmful_given_flip=float(harmful[flip == 1].mean()) if flip.sum() else None,
            net_accuracy_change=float(100 * (helpful.mean() - harmful.mean())),
            auc_flip={k: auc(v, flip) for k, v in preds.items()},
            auc_harmful={k: auc(v, harmful) for k, v in preds.items()},
            n_positives=int(harmful.sum()),
            corr_Qgrad_Qsampled=float(np.corrcoef(
                Q_grad[np.isfinite(Q_grad) & np.isfinite(Q_samp)],
                Q_samp[np.isfinite(Q_grad) & np.isfinite(Q_samp)])[0, 1])
            if np.isfinite(Q_grad).sum() > 2 else None)
        LOGGER.info("  W%d flip=%.1f%% harmful=%.1f%% (of flips %.0f%%) net=%+.2f",
                    bits, 100 * flip.mean(), 100 * harmful.mean(),
                    100 * (cells[str(bits)]["harmful_given_flip"] or 0),
                    cells[str(bits)]["net_accuracy_change"])

    del stu, base_enc
    torch.cuda.empty_cache()
    save_json(dict(dataset=args.dataset, ratio=args.ratio, seed=args.seed,
                   ft_encoder=bool(args.ft_encoder), samples=args.samples,
                   n_test=len(test), head_val_rho=float(head.val_rho), cells=cells,
                   runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps(cells, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
