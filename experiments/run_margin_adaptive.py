"""E13 — Margin-adaptive budgets: can the decision be moved off the knife edge?

The characterisation result (§9, §13) is that sentence selection sits on a knife
edge: the gap between the last sentence kept and the first rejected has a median
of ~0.015 on a score range of 1.0, so a 4-bit encoder (score shift ~0.34) changes
47% of documents' selections and even a change of *batch padding* changes 15%.

Every previous attempt tried to make the perturbation smaller — stabilise the
encoder, quantise more carefully. This tries the other side: leave the encoder
alone and make the *decision* less marginal, per document, using a quantity that
is free at serving time because the scores have already been computed.

Policies (all at a matched **average** token budget, enforced globally so no
policy can buy accuracy by simply keeping more text):

  ``fixed``       the standard rule: keep ceil(r * tokens) for every document
  ``margin``      spend the budget where the decision is unclear — documents with
                  a thin margin at the nominal cut get a larger share, thick ones
                  a smaller share
  ``inverse``     the same reallocation with the sign flipped. If `margin` works
                  for the reason claimed, this must be *worse* than `fixed`;
                  if both beat `fixed`, the gain is from budget variance, not
                  from the margin signal
  ``random``      reallocate the same amount at random — controls for the fact
                  that any variable budget changes the length distribution

Reported per policy: accuracy, realised token retention, and — the point of the
exercise — selection stability under a W4 encoder, since the claim is that a
thicker margin is what makes selection survive perturbation.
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
from cspkd.teachers import build_teacher_cache, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402

POLICIES = ["none", "fixed", "margin", "inverse", "random"]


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


def decision_margin(scores: np.ndarray, kept) -> float:
    """Score gap between the worst kept sentence and the best rejected one."""
    s = set(kept)
    rej = [i for i in range(len(scores)) if i not in s]
    if not kept or not rej:
        return float("inf")
    return float(min(scores[i] for i in kept) - max(scores[i] for i in rej))


def allocate(scores, sent_tokens, base_budgets, mode, strength, rng):
    """Reallocate a fixed *total* token budget across documents.

    The total is pinned to what `fixed` would spend, so every policy is compared
    at the same average retention. Only the distribution changes.
    """
    n = len(base_budgets)
    total = float(sum(base_budgets))
    if mode == "fixed":
        return list(base_budgets)

    base_kept = [take_to_budget(list(np.argsort(-scores[i], kind="stable")),
                                sent_tokens[i], base_budgets[i]) for i in range(n)]
    m = np.array([decision_margin(scores[i], base_kept[i]) for i in range(n)], float)
    finite = np.isfinite(m)
    if finite.sum() < 2:
        return list(base_budgets)
    # rank-normalise: thin margin -> high weight (or the reverse)
    r = np.zeros(n)
    order = np.argsort(m[finite])
    ranks = np.empty(order.size)
    ranks[order] = np.arange(order.size) / max(order.size - 1, 1)
    r[finite] = 1.0 - ranks if mode == "margin" else ranks
    if mode == "random":
        r = rng.random(n)
    r = r - r.mean()
    scale = np.array(base_budgets, float)
    new = scale * (1.0 + strength * r)
    new = np.clip(new, 1.0, None)
    new *= total / max(new.sum(), 1e-9)          # renormalise to the same total
    return [int(round(x)) for x in new]


def train_eval(student_id, tr_texts, tr_labels, te_texts, te_labels, n_labels, device, args):
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch.nn.functional as F
    from cspkd.teachers import TextDS, collate

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(student_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        student_id, num_labels=n_labels).to(device)
    dl = DataLoader(TextDS(tr_texts, tr_labels, tok, args.max_len),
                    batch_size=args.bs, shuffle=True, collate_fn=collate(tok))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1,
                                            total_iters=max(1, args.epochs * len(dl)))
    model.train()
    for _ in range(args.epochs):
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            loss = F.cross_entropy(model(**b).logits, b["labels"])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
    model.eval()
    pred = predict_logits(model, tok, te_texts, device, max_len=args.max_len).argmax(-1)
    y = np.asarray(te_labels)
    del model; torch.cuda.empty_cache()
    return dict(accuracy=float(accuracy_score(y, pred) * 100),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0) * 100))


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--strength", type=float, default=0.6,
                    help="how far budgets may move from the fixed allocation")
    ap.add_argument("--quant-bits", type=int, default=4)
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/parallel/e13_margin_adaptive")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.outdir / f"{args.dataset}__r{args.ratio}__k{args.strength}__s{args.seed}.json"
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
    ev_tr = []
    for i in range(len(train)):
        w = ens.weights[i].numpy()
        fused = np.tensordot(w, ctr.sent_logits[i], axes=(0, 0))
        ev_tr.append(sentence_evidence(fused, ens.probs[i].numpy(), multilabel=False))

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    etok = AutoTokenizer.from_pretrained(args.encoder)
    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()

    def embed(model, exs):
        return [sentence_embeddings(model, etok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
                for e in exs]

    emb_tr, emb_te = embed(enc, train), embed(enc, test)
    enc_q = fake_quantize_(copy.deepcopy(enc), args.quant_bits)
    emb_te_q = embed(enc_q, test)
    del enc_q; torch.cuda.empty_cache()

    def extras_for(embs, lens):
        o = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            o.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                      np.array([pr.get(i, 0.0) for i in range(n)])))
        return o

    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]
    ex_tr, ex_te = extras_for(emb_tr, sl_tr), extras_for(emb_te, sl_te)
    ex_te_q = extras_for(emb_te_q, sl_te)
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)

    sc_tr = [np.asarray(head.score(emb_tr[i], *ex_tr[i]), float) for i in range(len(train))]
    sc_te = [np.asarray(head.score(emb_te[i], *ex_te[i]), float) for i in range(len(test))]
    sc_te_q = [np.asarray(head.score(emb_te_q[i], *ex_te_q[i]), float) for i in range(len(test))]

    b_tr = [int(round(args.ratio * sum(s))) for s in sl_tr]
    b_te = [int(round(args.ratio * sum(s))) for s in sl_te]
    tok_full = float(np.mean([len(stok(e.text, truncation=True,
                                       max_length=args.max_len)["input_ids"]) for e in test]))
    rng = np.random.default_rng(args.seed)

    rows = {}
    for pol in [p.strip() for p in args.policies.split(",") if p.strip()]:
        if pol == "none":
            ktr = [list(range(len(e.sentences))) for e in train]
            kte = [list(range(len(e.sentences))) for e in test]
        else:
            btr = allocate(sc_tr, sl_tr, b_tr, pol, args.strength, rng)
            bte = allocate(sc_te, sl_te, b_te, pol, args.strength, rng)
            ktr = [take_to_budget(list(np.argsort(-sc_tr[i], kind="stable")), sl_tr[i], btr[i])
                   for i in range(len(train))]
            kte = [take_to_budget(list(np.argsort(-sc_te[i], kind="stable")), sl_te[i], bte[i])
                   for i in range(len(test))]
        tr_txt = [join(e.sentences, ktr[i]) for i, e in enumerate(train)]
        te_txt = [join(e.sentences, kte[i]) for i, e in enumerate(test)]
        tokp = float(np.mean([len(stok(t, truncation=True,
                                       max_length=args.max_len)["input_ids"]) for t in te_txt]))
        sc_ = train_eval(args.student, tr_txt, [e.label for e in train],
                         te_txt, [e.label for e in test], meta["n_labels"], device, args)
        # the mechanism the policy claims to exploit
        if pol == "none":
            marg, stab = None, None
        else:
            marg = float(np.median([decision_margin(sc_te[i], kte[i]) for i in range(len(test))
                                    if np.isfinite(decision_margin(sc_te[i], kte[i]))]))
            kq = [take_to_budget(list(np.argsort(-sc_te_q[i], kind="stable")), sl_te[i], bte[i])
                  for i in range(len(test))]
            stab = float(np.mean([len(set(kte[i]) & set(kq[i])) / max(1, len(kte[i]))
                                  for i in range(len(test))]))
        rows[pol] = dict(**sc_, token_retention_pct=round(100 * tokp / max(tok_full, 1e-9), 2),
                         median_margin=None if marg is None else round(marg, 5),
                         stability_w4=None if stab is None else round(stab, 4))
        LOGGER.info("  %-8s acc=%.2f tok=%.1f%% margin=%s stab=%s", pol, sc_["accuracy"],
                    rows[pol]["token_retention_pct"], rows[pol]["median_margin"],
                    rows[pol]["stability_w4"])

    g = lambda p, f="accuracy": rows[p][f] if p in rows else None  # noqa: E731
    result = dict(dataset=args.dataset, ratio=args.ratio, seed=args.seed,
                  strength=args.strength, quant_bits=args.quant_bits,
                  n_train=len(train), n_test=len(test), policies=rows,
                  margin_minus_fixed=(None if None in (g("margin"), g("fixed"))
                                      else round(g("margin") - g("fixed"), 3)),
                  inverse_minus_fixed=(None if None in (g("inverse"), g("fixed"))
                                       else round(g("inverse") - g("fixed"), 3)),
                  random_minus_fixed=(None if None in (g("random"), g("fixed"))
                                      else round(g("random") - g("fixed"), 3)),
                  stability_margin_minus_fixed=(
                      None if None in (g("margin", "stability_w4"), g("fixed", "stability_w4"))
                      else round(g("margin", "stability_w4") - g("fixed", "stability_w4"), 4)),
                  runtime_s=round(time.time() - t0, 1))
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
