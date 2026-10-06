"""E21 — FAQD gate: does predicted quantisation sensitivity predict anything?

FAQD's first step estimates, per document and *before* quantising, how much
quantisation will move sentence scores, and uses that estimate both to pick
which documents to intervene on and as the target margin. Every later step
inherits that estimate, so it is the gate: if the prediction does not track the
perturbation that actually occurs, the fragility set is arbitrary and the margin
target is a made-up number.

Two things have to hold, and they are different:

  1. **Validity** — does the predicted sensitivity correlate with the observed
     score shift when the encoder is actually quantised?
  2. **Marginal value** — does it beat the quantities already available for
     free? The decision margin is the obvious competitor: FAQD's fragility test
     is `margin < sigma_hat`, which reduces to thresholding the margin alone
     whenever sigma_hat is roughly constant across documents. So the dispersion
     of sigma_hat, and whether it improves flip prediction *over the margin*,
     decide whether STEP 1 earns its complexity.

Predictors compared, all computed without quantising:
  ``grad``      first-order: ||d score / d embedding|| x expected embedding
                perturbation at bit-width b — FAQD's proposal
  ``margin``    the decision margin alone (free, already computed)
  ``embnorm``   embedding magnitude, a crude scale proxy
  ``nsent``     sentence count, the cheapest possible baseline

Targets: the observed max score shift under real fake-quantisation, and the
binary event the method actually cares about — did the selected subset change.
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
from cspkd.teachers import build_teacher_cache  # noqa: E402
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


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return None
    def rk(x):
        o = np.argsort(x, kind="stable")
        r = np.empty(len(x), float); r[o] = np.arange(len(x), dtype=float); return r
    ra, rb = rk(a) - rk(a).mean(), rk(b) - rk(b).mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else None


def auc(scores, labels):
    """Probability a positive outranks a negative (Mann-Whitney)."""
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


def fake_quantize_(model, bits):
    if bits <= 0:
        return model
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                w = m.weight.data
                qmax = 2 ** (bits - 1) - 1
                sc = w.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
                m.weight.copy_(torch.clamp(torch.round(w / sc), -qmax - 1, qmax) * sc)
    return model


def head_grad_norms(head, emb, extra, device="cpu"):
    """||d score_i / d embedding_i|| for every sentence, through the fitted head.

    The head is a small MLP, so this is exact and costs one backward per
    document — no quantisation and no teacher involved, which is the point.
    """
    import torch.nn.functional as F

    st = {k: torch.as_tensor(v).float() for k, v in head.state.items()}
    mu = torch.tensor(head.mu).float()
    sg = torch.tensor(head.sigma).float()
    e = torch.tensor(emb, dtype=torch.float32, requires_grad=True)
    ex = torch.tensor(np.stack(extra, 1), dtype=torch.float32)
    x = (torch.cat([e, ex], 1) - mu) / sg
    h = F.relu(F.linear(x, st["0.weight"], st["0.bias"]))
    s = F.linear(h, st["2.weight"], st["2.bias"]).squeeze(-1)
    g, = torch.autograd.grad(s.sum(), e)
    return g.norm(dim=1).detach().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", default="4,3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/parallel/e21_sensitivity_gate")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.outdir / f"{args.dataset}__r{args.ratio}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}"); return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from transformers import AutoModel, AutoTokenizer
    from cspkd.teachers import sentence_embeddings

    tids = [t.strip() for t in args.teachers.split(",")]
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if meta["multilabel"]:
        print("multilabel unsupported"); return 0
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
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    ens = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=False)
    ev_tr = [sentence_evidence(np.tensordot(ens.weights[i].numpy(), ctr.sent_logits[i],
                                            axes=(0, 0)),
                               ens.probs[i].numpy(), multilabel=False)
             for i in range(len(train))]

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    etok = AutoTokenizer.from_pretrained(args.encoder)
    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()

    def embed(model, exs):
        return [sentence_embeddings(model, etok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
                for e in exs]

    emb_tr, emb_te = embed(enc, train), embed(enc, test)
    q_emb = {}
    for b in [int(x) for x in args.bits.split(",")]:
        qm = fake_quantize_(copy.deepcopy(enc), b)
        q_emb[b] = embed(qm, test)
        del qm; torch.cuda.empty_cache()
    del enc; torch.cuda.empty_cache()

    def extras(embs, lens):
        o = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            o.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                      np.array([pr.get(j, 0.0) for j in range(n)])))
        return o

    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]
    ex_tr, ex_te = extras(emb_tr, sl_tr), extras(emb_te, sl_te)
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)

    s_fp = [np.asarray(head.score(emb_te[i], *ex_te[i]), float) for i in range(len(test))]
    b_te = [int(round(args.ratio * sum(s))) for s in sl_te]
    kept_fp = [take_to_budget(list(np.argsort(-s_fp[i], kind="stable")), sl_te[i], b_te[i])
               for i in range(len(test))]

    def margin_of(i):
        s = set(kept_fp[i])
        rej = [j for j in range(len(s_fp[i])) if j not in s]
        if not kept_fp[i] or not rej:
            return np.inf
        return float(min(s_fp[i][j] for j in kept_fp[i]) - max(s_fp[i][j] for j in rej))

    LOGGER.info("computing gradient-based sensitivity (no quantisation involved)")
    grad = []
    for i in range(len(test)):
        if emb_te[i].shape[0] < 2:
            grad.append(np.nan); continue
        grad.append(float(np.max(head_grad_norms(head, emb_te[i], ex_te[i]))))

    margins = np.array([margin_of(i) for i in range(len(test))])
    embnorm = np.array([float(np.linalg.norm(emb_te[i], axis=1).mean())
                        if emb_te[i].shape[0] else np.nan for i in range(len(test))])
    nsent = np.array([float(len(e.sentences)) for e in test])
    grad = np.array(grad)

    cells = {}
    for b, qe in q_emb.items():
        ex_q = extras(qe, sl_te)
        s_q = [np.asarray(head.score(qe[i], *ex_q[i]), float) for i in range(len(test))]
        obs = np.array([float(np.abs(s_q[i] - s_fp[i]).max()) if len(s_fp[i]) else np.nan
                        for i in range(len(test))])
        kept_q = [take_to_budget(list(np.argsort(-s_q[i], kind="stable")), sl_te[i], b_te[i])
                  for i in range(len(test))]
        flipped = np.array([int(set(kept_q[i]) != set(kept_fp[i])) for i in range(len(test))])
        # FAQD's first-order prediction: ||d score/d emb|| x embedding perturbation
        demb = np.array([float(np.abs(qe[i] - emb_te[i]).max()) if emb_te[i].shape[0] else np.nan
                         for i in range(len(test))])
        sigma_hat = grad * demb

        preds = {"grad_x_demb": sigma_hat, "grad_only": grad,
                 "neg_margin": -margins, "embnorm": embnorm, "nsent": nsent}
        row = dict(observed_shift_mean=float(np.nanmean(obs)),
                   flip_rate=float(flipped.mean()),
                   sigma_hat_cv=float(np.nanstd(sigma_hat) / max(abs(np.nanmean(sigma_hat)), 1e-12)),
                   corr_with_shift={k: spearman(v, obs) for k, v in preds.items()},
                   auc_flip={k: auc(v, flipped) for k, v in preds.items()})
        # does sigma_hat add anything on top of the margin?
        both = np.where(np.isfinite(margins), sigma_hat - margins, np.nan)
        row["auc_flip"]["sigma_minus_margin"] = auc(both, flipped)
        cells[str(b)] = row
        LOGGER.info("  W%d: flip=%.1f%% corr(sigma,shift)=%s auc(sigma)=%s auc(margin)=%s",
                    b, 100 * flipped.mean(),
                    None if row["corr_with_shift"]["grad_x_demb"] is None
                    else round(row["corr_with_shift"]["grad_x_demb"], 3),
                    None if row["auc_flip"]["grad_x_demb"] is None
                    else round(row["auc_flip"]["grad_x_demb"], 3),
                    None if row["auc_flip"]["neg_margin"] is None
                    else round(row["auc_flip"]["neg_margin"], 3))

    save_json(dict(dataset=args.dataset, ratio=args.ratio, seed=args.seed,
                   n_test=len(test), head_val_rho=float(head.val_rho),
                   cells=cells, runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps(cells, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
