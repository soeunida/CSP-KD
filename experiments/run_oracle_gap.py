"""E20 — What does the teacher-evidence oracle know that the head does not?

§20 left a specific gap: at r=0.2 the deployable selector closes ~59% of the
random-to-oracle span, and neither a better target (measured LOO) nor redundancy
handling moves it. So the missing information is not in the target and not in
the sentence-similarity structure.

Note what the oracle actually computes: it runs the **teacher classifier on each
sentence in isolation** and scores the result against the class the teacher
predicts for the whole document. The head, by contrast, sees a mean-pooled
embedding from a generic encoder plus position, length and centrality. Two
things differ, and they are separable:

  (i)  the representation is **task-fine-tuned** rather than generic;
  (ii) the signal is a **classifier output**, not an embedding.

This walks a ladder, adding one at a time, and measures where the span closes:

  ``head_emb``        current: generic embeddings + position/length/centrality
  ``head_emb_ft``     same head, embeddings from a **task-fine-tuned** encoder
                      (deployable: it is student-sized, and no teacher is needed)
  ``head_doc``        adds document context — similarity to the document mean and
                      the document embedding, which is what `doc_probs` gives the
                      oracle for free
  ``head_sentlogit``  adds the **student classifier's own logits for the sentence
                      read alone** — the deployable analogue of what the oracle
                      does, at the cost of one small forward per sentence
  ``oracle``          the teacher's version; ceiling
  ``random`` / ``none`` floor and reference

If `head_sentlogit` closes most of the remaining span, the answer is "the oracle
is a classifier, and embeddings cannot substitute for one" — which is a concrete,
costed prescription rather than another head. If it does not, the information is
in the teacher's parameters and no deployable selector will reach it.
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


@torch.no_grad()
def sentence_logits_batched(model, tok, examples, device, max_len=128, bs=256):
    """Classifier logits for every sentence, batched across document boundaries."""
    flat, span = [], []
    for e in examples:
        span.append((len(flat), len(e.sentences)))
        flat.extend(e.sentences)
    outs = []
    for i in range(0, len(flat), bs):
        enc = tok(flat[i:i + bs], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(device)
        outs.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    P = np.concatenate(outs, 0) if outs else np.zeros((0, 2), np.float32)
    return [P[o:o + n] if n else np.zeros((0, P.shape[1] if P.size else 2), np.float32)
            for o, n in span]


def doc_context_feats(emb):
    """Similarity to the document mean — the cheapest form of 'seen in context'."""
    if emb.shape[0] == 0:
        return np.zeros((0, 2), np.float32)
    x = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    mu = x.mean(0, keepdims=True)
    mu = mu / max(np.linalg.norm(mu), 1e-9)
    cos = (x @ mu.T).ravel()
    return np.stack([cos, cos - cos.mean()], 1).astype(np.float32)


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
    del model; torch.cuda.empty_cache()
    y = np.asarray(te_labels)
    return dict(accuracy=float(accuracy_score(y, pred) * 100),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0) * 100))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratios", default="0.3,0.2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms",
                    default="none,random,head_emb,head_emb_ft,head_doc,head_sentlogit,oracle")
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
    ap.add_argument("--outdir", default="results/parallel/e20_oracle_gap")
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

    def evid(cache, exs):
        ens = fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=False)
        return [sentence_evidence(np.tensordot(ens.weights[i].numpy(), cache.sent_logits[i],
                                               axes=(0, 0)),
                                  ens.probs[i].numpy(), multilabel=False)
                for i in range(len(exs))]

    ev_tr, ev_te = evid(ctr, train), evid(cte, test)

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    etok = AutoTokenizer.from_pretrained(args.encoder)
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]

    def embed_with(model, exs):
        return [sentence_embeddings(model, etok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
                for e in exs]

    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()
    emb_tr, emb_te = embed_with(enc, train), embed_with(enc, test)
    del enc; torch.cuda.empty_cache()

    want = {a.strip() for a in args.arms.split(",")}
    ft_model = ft_tok = None
    if want & {"head_emb_ft", "head_sentlogit"}:
        LOGGER.info("fine-tuning a deployable student-sized classifier for features")
        ft_model, ft_tok = finetune(args.encoder, train, meta["n_labels"], device,
                                    epochs=args.teacher_epochs, max_len=args.max_len,
                                    seed=args.seed)
    emb_ft_tr = emb_ft_te = None
    if "head_emb_ft" in want:
        body = getattr(ft_model, "base_model", ft_model)
        emb_ft_tr = [sentence_embeddings(body, ft_tok, e.sentences, device, max_len=128)
                     if e.sentences else np.zeros((0, body.config.hidden_size), np.float32)
                     for e in train]
        emb_ft_te = [sentence_embeddings(body, ft_tok, e.sentences, device, max_len=128)
                     if e.sentences else np.zeros((0, body.config.hidden_size), np.float32)
                     for e in test]
    sp_tr = sp_te = None
    if "head_sentlogit" in want:
        ft_model.to(device)
        sp_tr = sentence_logits_batched(ft_model, ft_tok, train, device)
        sp_te = sentence_logits_batched(ft_model, ft_tok, test, device)
        ft_model.to("cpu")
    if ft_model is not None:
        del ft_model
        torch.cuda.empty_cache()

    def extras(embs, lens, extra_cols=None):
        o = []
        for i, (e, ln) in enumerate(zip(embs, lens)):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            base = (np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                    np.array([pr.get(j, 0.0) for j in range(n)]))
            o.append(base if extra_cols is None else base)
        return o

    def stack_feats(embs, add):
        """Concatenate extra per-sentence columns onto the embedding matrix."""
        if add is None:
            return embs
        return [np.concatenate([embs[i], add[i]], 1).astype(np.float32)
                if embs[i].shape[0] else embs[i] for i in range(len(embs))]

    heads, scores = {}, {}
    variants = {
        "head_emb": (emb_tr, emb_te, None, None),
        "head_emb_ft": (emb_ft_tr, emb_ft_te, None, None),
        "head_doc": (emb_tr, emb_te,
                     [doc_context_feats(e) for e in emb_tr] if emb_tr else None,
                     [doc_context_feats(e) for e in emb_te] if emb_te else None),
        "head_sentlogit": (emb_tr, emb_te, sp_tr, sp_te),
    }
    for name, (a, b, ea, eb) in variants.items():
        if name not in want or a is None:
            continue
        ftr, fte = stack_feats(a, ea), stack_feats(b, eb)
        ex_tr, ex_te = extras(ftr, sl_tr), extras(fte, sl_te)
        h = fit_rank_head(ftr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)
        heads[name] = float(h.val_rho)
        scores[name] = ([np.asarray(h.score(ftr[i], *ex_tr[i]), float) for i in range(len(train))],
                        [np.asarray(h.score(fte[i], *ex_te[i]), float) for i in range(len(test))])
        LOGGER.info("  %-16s val_rho=%.3f", name, h.val_rho)

    y_tr, y_te = [e.label for e in train], [e.label for e in test]
    rng = np.random.default_rng(args.seed)
    cells = {}
    for r in [float(x) for x in args.ratios.split(",")]:
        b_tr = [int(round(r * sum(s))) for s in sl_tr]
        b_te = [int(round(r * sum(s))) for s in sl_te]

        def by(s_tr, s_te):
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
        for k in scores:
            picks[k] = by(*scores[k])
        if "oracle" in want:
            picks["oracle"] = by([np.asarray(x, float) for x in ev_tr],
                                 [np.asarray(x, float) for x in ev_te])

        res = {}
        for name, (ktr, kte) in picks.items():
            res[name] = train_eval(args.student,
                                   [join(e.sentences, ktr[i]) for i, e in enumerate(train)], y_tr,
                                   [join(e.sentences, kte[i]) for i, e in enumerate(test)], y_te,
                                   meta["n_labels"], device, args)
            LOGGER.info("  r=%.2f %-16s acc=%.2f", r, name, res[name]["accuracy"])
        if "none" in want:
            res["none"] = train_eval(args.student, [e.text for e in train], y_tr,
                                     [e.text for e in test], y_te, meta["n_labels"], device, args)

        g = lambda k: res[k]["accuracy"] if k in res else None  # noqa: E731
        rnd, orc = g("random"), g("oracle")
        span = None if None in (rnd, orc) else orc - rnd
        pct = {}
        for k in scores:
            v = g(k)
            if span and abs(span) > 1e-9 and v is not None:
                pct[k] = round(100 * (v - rnd) / span, 1)
        cells[str(r)] = dict(arms=res, span=None if span is None else round(span, 3),
                             pct_of_span_closed=pct)

    save_json(dict(dataset=args.dataset, seed=args.seed, head_val_rho=heads,
                   ratios=[float(x) for x in args.ratios.split(",")],
                   n_train=len(train), n_test=len(test), cells=cells,
                   runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "arms"}
                      for k, v in cells.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
