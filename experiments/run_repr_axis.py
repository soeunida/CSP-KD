"""E22 — Pushing the representation axis, the one that cleared its gate.

§21 found the missing ingredient: swapping the generic sentence encoder for a
task-fine-tuned one of the same size closed +15 points of the random-to-oracle
span at r=0.2, while adding classifier outputs (+2.2) or document-context
features (-5.9) did not. Seven proposals that added objectives, losses or
policies all failed their gates; the one that worked changed the representation.

So push that axis and find where it saturates. Four moves, cheapest first:

  ``ft_doc``      fine-tuned on the document-level task — what §21 measured
  ``ft_sent``     fine-tuned on **sentences** carrying the document label. The
                  scorer reads sentences in isolation, so adapting the encoder
                  under the same conditions it will be used in should matter
                  more than adapting it on whole documents.
  ``ft_evidence`` fine-tuned to regress the teacher's evidence score directly,
                  end-to-end, instead of freezing the encoder and fitting a head
                  on top — this asks whether freezing was the binding constraint.
  ``ft_larger``   a larger fine-tuned encoder, to separate "task adaptation" from
                  "capacity". If capacity is what matters, this beats ft_doc at
                  equal adaptation; if adaptation is what matters, it does not.

Controls carried through: ``generic`` (the original head), ``random``, ``oracle``
and ``none``. Everything is scored the same way as §21 — percent of the
random-to-oracle span closed at r in {0.3, 0.2} — so the numbers are directly
comparable to that table.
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
from cspkd.data import Example, load_dataset_split  # noqa: E402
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


def sentence_level_examples(docs, max_per_doc=8, seed=0):
    """Sentences labelled with their document's label.

    A noisy target — not every sentence carries the label — but it adapts the
    encoder under the condition it is actually used in: one sentence at a time.
    """
    rng = np.random.default_rng(seed)
    out = []
    for e in docs:
        idx = list(range(len(e.sentences)))
        if len(idx) > max_per_doc:
            idx = sorted(rng.choice(idx, size=max_per_doc, replace=False).tolist())
        for i in idx:
            out.append(Example(sentences=[e.sentences[i]], label=e.label,
                               text=e.sentences[i]))
    return out


def finetune_regressor(encoder_id, docs, targets, device, epochs=2, lr=2e-5,
                       bs=16, max_len=128, seed=42):
    """Fine-tune the encoder end-to-end to predict per-sentence evidence.

    §21 froze the encoder and fitted a head on top. This removes that constraint
    so the two can be told apart.
    """
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(encoder_id)
    enc = AutoModel.from_pretrained(encoder_id).to(device)
    head = nn.Linear(enc.config.hidden_size, 1).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=lr)
    pairs = [(s, float(t)) for e, tg in zip(docs, targets)
             for s, t in zip(e.sentences, np.asarray(tg).ravel())]
    rng = np.random.default_rng(seed)
    enc.train(); head.train()
    for ep in range(epochs):
        order = rng.permutation(len(pairs))
        tot = 0.0
        for i in range(0, len(order) - bs + 1, bs):
            b = [pairs[j] for j in order[i:i + bs]]
            encd = tok([x[0] for x in b], padding=True, truncation=True,
                       max_length=max_len, return_tensors="pt").to(device)
            h = enc(**encd).last_hidden_state
            m = encd["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp_min(1e-6)
            loss = F.mse_loss(head(v).squeeze(-1),
                              torch.tensor([x[1] for x in b], device=device).float())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
            opt.step(); tot += float(loss.detach())
        LOGGER.info("    ft_evidence epoch %d/%d mse=%.5f", ep + 1, epochs,
                    tot / max(1, len(order) // bs))
    enc.eval()
    return enc, tok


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
                    default="none,random,generic,ft_doc,ft_sent,ft_evidence,ft_larger,oracle")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--larger-encoder", default="bert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--ft-epochs", type=int, default=2)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/parallel/e22_repr_axis")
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
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]
    want = {a.strip() for a in args.arms.split(",")}

    def embed_pair(model, tok):
        def go(exs):
            return [sentence_embeddings(model, tok, e.sentences, device, max_len=128)
                    if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
                    for e in exs]
        return go(train), go(test)

    encoders = {}
    if "generic" in want:
        m = AutoModel.from_pretrained(args.encoder).to(device).eval()
        encoders["generic"] = embed_pair(m, AutoTokenizer.from_pretrained(args.encoder))
        del m; torch.cuda.empty_cache()
    if "ft_doc" in want:
        LOGGER.info("ft_doc: fine-tuning on the document task")
        fm, ft = finetune(args.encoder, train, meta["n_labels"], device,
                          epochs=args.teacher_epochs, max_len=args.max_len, seed=args.seed)
        encoders["ft_doc"] = embed_pair(getattr(fm, "base_model", fm), ft)
        del fm; torch.cuda.empty_cache()
    if "ft_sent" in want:
        LOGGER.info("ft_sent: fine-tuning on sentences with the document label")
        sents = sentence_level_examples(train, seed=args.seed)
        LOGGER.info("  %d sentence-level examples", len(sents))
        fm, ft = finetune(args.encoder, sents, meta["n_labels"], device,
                          epochs=args.ft_epochs, max_len=128, seed=args.seed)
        encoders["ft_sent"] = embed_pair(getattr(fm, "base_model", fm), ft)
        del fm; torch.cuda.empty_cache()
    if "ft_evidence" in want:
        LOGGER.info("ft_evidence: end-to-end regression onto teacher evidence")
        em, et = finetune_regressor(args.encoder, train, ev_tr, device,
                                    epochs=args.ft_epochs, seed=args.seed)
        encoders["ft_evidence"] = embed_pair(em, et)
        del em; torch.cuda.empty_cache()
    if "ft_larger" in want:
        LOGGER.info("ft_larger: same adaptation, bigger encoder (%s)", args.larger_encoder)
        fm, ft = finetune(args.larger_encoder, train, meta["n_labels"], device,
                          epochs=args.teacher_epochs, max_len=args.max_len, seed=args.seed)
        encoders["ft_larger"] = embed_pair(getattr(fm, "base_model", fm), ft)
        del fm; torch.cuda.empty_cache()

    def extras(embs, lens):
        o = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            o.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                      np.array([pr.get(j, 0.0) for j in range(n)])))
        return o

    scores, rho = {}, {}
    for name, (etr, ete) in encoders.items():
        ex_tr, ex_te = extras(etr, sl_tr), extras(ete, sl_te)
        h = fit_rank_head(etr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)
        rho[name] = float(h.val_rho)
        scores[name] = ([np.asarray(h.score(etr[i], *ex_tr[i]), float) for i in range(len(train))],
                        [np.asarray(h.score(ete[i], *ex_te[i]), float) for i in range(len(test))])
        LOGGER.info("  %-12s val_rho=%.3f", name, h.val_rho)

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
            LOGGER.info("  r=%.2f %-12s acc=%.2f", r, name, res[name]["accuracy"])
        if "none" in want:
            res["none"] = train_eval(args.student, [e.text for e in train], y_tr,
                                     [e.text for e in test], y_te, meta["n_labels"], device, args)

        g = lambda k: res[k]["accuracy"] if k in res else None  # noqa: E731
        rnd, orc = g("random"), g("oracle")
        span = None if None in (rnd, orc) else orc - rnd
        pct = {k: round(100 * (g(k) - rnd) / span, 1)
               for k in scores if span and abs(span) > 1e-9 and g(k) is not None}
        cells[str(r)] = dict(arms=res, span=None if span is None else round(span, 3),
                             pct_of_span_closed=pct)

    save_json(dict(dataset=args.dataset, seed=args.seed, head_val_rho=rho,
                   ratios=[float(x) for x in args.ratios.split(",")],
                   n_train=len(train), n_test=len(test), cells=cells,
                   runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "arms"}
                      for k, v in cells.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
