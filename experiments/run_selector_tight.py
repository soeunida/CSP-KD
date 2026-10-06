"""E19 — Improving the selector where selection actually matters (r <= 0.3).

E18 established that the value of selection is a function of compression: an
informed selector beats random by +2.5 at r=0.7 and +6.7 at r=0.3, and the
teacher-evidence oracle reaches +11.5 there. So roughly half the achievable
value at tight budgets is unclaimed — and, critically, several selector ideas in
this project were closed at r=0.5, where E18 now shows the measurement had
little power to distinguish anything.

This re-opens them at the operating point where they can be seen:

  ``random``        floor at the same token budget
  ``evidence_head`` the current deployable selector (formula target)
  ``loo_head``      same architecture, trained on **measured** leave-one-out
                    importance instead of the evidence formula. §8 measured the
                    formula's rank correlation with LOO at only 0.26-0.35, so
                    this asks whether a better target is what is missing.
  ``mmr``           redundancy-aware selection. Closed at r=0.5 (§8), but
                    redundancy is exactly what runs out at a tight budget, so
                    this is the arm E18's mechanism predicts should recover.
  ``oracle``        teacher evidence ranking — the ceiling, not deployable
  ``none``          no pruning

Reported at r in {0.3, 0.2}. The question is not "does X beat none" — at these
budgets nothing will — but **how much of the random-to-oracle span each selector
closes**, which is the quantity E18 showed is budget-dependent.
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
from cspkd.evidence_head import fit_rank_head  # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph  # noqa: E402
from cspkd.salience import sentence_evidence  # noqa: E402
from cspkd.set_selector import mmr_select  # noqa: E402
from cspkd.teachers import build_teacher_cache, predict_logits  # noqa: E402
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


@torch.no_grad()
def loo_importance(models, examples, doc_probs, device, max_len, bs=128, max_sent=24):
    """Leave-one-sentence-out importance, batched across documents.

    Batching across document boundaries is what makes this affordable: scoring
    one document at a time issues batches of ~10 and leaves the GPU idle, which
    is the same mistake that made the embedding step look expensive in E12.
    """
    for m, _ in models:
        m.to(device)
    reqs, span = [], []
    for ex in examples:
        n = min(len(ex.sentences), max_sent)
        span.append((len(reqs), n))
        for j in range(n):
            reqs.append(" ".join(ex.sentences[k] for k in range(n) if k != j)
                        or ex.sentences[0])
    acc = None
    try:
        for model, tok in models:
            outs = []
            for i in range(0, len(reqs), bs):
                enc = tok(reqs[i:i + bs], padding=True, truncation=True,
                          max_length=max_len, return_tensors="pt").to(device)
                outs.append(torch.softmax(model(**enc).logits.float(), -1).cpu())
            p = torch.cat(outs, 0) if outs else torch.zeros(0)
            acc = p if acc is None else acc + p
    finally:
        for m, _ in models:
            m.to("cpu")
        torch.cuda.empty_cache()
    P = acc / len(models)

    out = []
    for d, (off, n) in enumerate(span):
        full = np.asarray(doc_probs[d], float)
        y = int(np.argmax(full))
        if n == 0:
            out.append(np.zeros(len(examples[d].sentences), np.float32)); continue
        drop = full[y] - P[off:off + n, y].numpy()
        lo, hi = float(drop.min()), float(drop.max())
        s = (np.ones(n, np.float32) if hi - lo < 1e-9
             else ((drop - lo) / (hi - lo)).astype(np.float32))
        if n < len(examples[d].sentences):
            s = np.concatenate([s, np.zeros(len(examples[d].sentences) - n, np.float32)])
        out.append(s)
    return out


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratios", default="0.3,0.2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default="none,random,evidence_head,loo_head,mmr,oracle")
    ap.add_argument("--mmr-lambda", type=float, default=0.5)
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
    ap.add_argument("--outdir", default="results/parallel/e19_selector_tight")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.outdir / f"{args.dataset}__s{args.seed}.json"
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
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, False,
                                 epochs=args.teacher_epochs, max_len=args.max_len,
                                 seed=args.seed, models=handles, with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    def ev_and_probs(cache, exs):
        ens = fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=False)
        o = []
        for i in range(len(exs)):
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, cache.sent_logits[i], axes=(0, 0))
            o.append(sentence_evidence(fused, ens.probs[i].numpy(), multilabel=False))
        return o, ens.probs.numpy()

    ev_tr, dp_tr = ev_and_probs(ctr, train)
    ev_te, dp_te = ev_and_probs(cte, test)

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    etok = AutoTokenizer.from_pretrained(args.encoder)
    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()
    emb_tr = [sentence_embeddings(enc, etok, e.sentences, device, max_len=128)
              if e.sentences else np.zeros((0, enc.config.hidden_size), np.float32)
              for e in train]
    emb_te = [sentence_embeddings(enc, etok, e.sentences, device, max_len=128)
              if e.sentences else np.zeros((0, enc.config.hidden_size), np.float32)
              for e in test]
    del enc; torch.cuda.empty_cache()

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

    heads = {}
    heads["evidence_head"] = fit_rank_head(emb_tr, ev_tr, ex_tr,
                                           epochs=args.head_epochs, seed=args.seed)
    want = {a.strip() for a in args.arms.split(",")}
    if "loo_head" in want:
        LOGGER.info("measuring leave-one-out importance on %d train docs", len(train))
        loo_tr = loo_importance(handles, train, dp_tr, device, args.max_len)
        heads["loo_head"] = fit_rank_head(emb_tr, loo_tr, ex_tr,
                                          epochs=args.head_epochs, seed=args.seed)
        LOGGER.info("loo head val_rho=%.3f (evidence head %.3f)",
                    heads["loo_head"].val_rho, heads["evidence_head"].val_rho)

    sc = {k: ([np.asarray(h.score(emb_tr[i], *ex_tr[i]), float) for i in range(len(train))],
              [np.asarray(h.score(emb_te[i], *ex_te[i]), float) for i in range(len(test))])
          for k, h in heads.items()}

    y_tr = [e.label for e in train]
    y_te = [e.label for e in test]
    rng = np.random.default_rng(args.seed)
    cells = {}

    for r in [float(x) for x in args.ratios.split(",")]:
        b_tr = [int(round(r * sum(s))) for s in sl_tr]
        b_te = [int(round(r * sum(s))) for s in sl_te]

        def by_score(s_tr, s_te):
            return ([take_to_budget(list(np.argsort(-s_tr[i], kind="stable")), sl_tr[i], b_tr[i])
                     for i in range(len(train))],
                    [take_to_budget(list(np.argsort(-s_te[i], kind="stable")), sl_te[i], b_te[i])
                     for i in range(len(test))])

        picks = {}
        if "random" in want:
            picks["random"] = ([take_to_budget(rng.permutation(len(train[i].sentences)).tolist(),
                                               sl_tr[i], b_tr[i]) for i in range(len(train))],
                               [take_to_budget(rng.permutation(len(test[i].sentences)).tolist(),
                                               sl_te[i], b_te[i]) for i in range(len(test))])
        for k in heads:
            if k in want:
                picks[k] = by_score(*sc[k])
        if "oracle" in want:
            picks["oracle"] = by_score([np.asarray(x, float) for x in ev_tr],
                                       [np.asarray(x, float) for x in ev_te])
        if "mmr" in want:
            rel_tr, rel_te = sc["evidence_head"]
            picks["mmr"] = ([mmr_select(emb_tr[i], rel_tr[i], sl_tr[i], b_tr[i], args.mmr_lambda)
                             for i in range(len(train))],
                            [mmr_select(emb_te[i], rel_te[i], sl_te[i], b_te[i], args.mmr_lambda)
                             for i in range(len(test))])

        res = {}
        for name, (ktr, kte) in picks.items():
            res[name] = train_eval(args.student,
                                   [join(e.sentences, ktr[i]) for i, e in enumerate(train)],
                                   y_tr,
                                   [join(e.sentences, kte[i]) for i, e in enumerate(test)],
                                   y_te, meta["n_labels"], device, args)
            LOGGER.info("  r=%.2f %-14s acc=%.2f", r, name, res[name]["accuracy"])
        if "none" in want:
            res["none"] = train_eval(args.student, [e.text for e in train], y_tr,
                                     [e.text for e in test], y_te, meta["n_labels"], device, args)

        g = lambda k: res[k]["accuracy"] if k in res else None  # noqa: E731
        rnd, orc = g("random"), g("oracle")
        span = None if None in (rnd, orc) else orc - rnd
        closed = {}
        for k in ("evidence_head", "loo_head", "mmr"):
            v = g(k)
            if None not in (v, rnd) and span:
                closed[k] = round(100 * (v - rnd) / span, 1) if abs(span) > 1e-9 else None
        cells[str(r)] = dict(arms=res, random_to_oracle_span=None if span is None else round(span, 3),
                             pct_of_span_closed=closed,
                             loo_minus_evidence=(None if None in (g("loo_head"), g("evidence_head"))
                                                 else round(g("loo_head") - g("evidence_head"), 3)),
                             mmr_minus_evidence=(None if None in (g("mmr"), g("evidence_head"))
                                                 else round(g("mmr") - g("evidence_head"), 3)))

    save_json(dict(dataset=args.dataset, seed=args.seed,
                   ratios=[float(x) for x in args.ratios.split(",")],
                   head_val_rho={k: round(float(h.val_rho), 4) for k, h in heads.items()},
                   n_train=len(train), n_test=len(test), cells=cells,
                   runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "arms"}
                      for k, v in cells.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
