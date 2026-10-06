"""E24 — Defending the W3 tight-budget regime, where the loss is real.

§25 measured the damage precisely: at W3 with r=0.3 the net accuracy change is
-7.4 points, against -0.6 at W4. It also showed why targeting cannot help — only
8-14% of flips are harmful and no predictor separates them (best AUC 0.65 at W4,
collapsing to 0.52 at W3). So the remaining options are **undifferentiated
defences**: things applied to every document because the damaging ones cannot be
identified.

Arms, all at r=0.3 unless stated:

  ``none``          no pruning — reference
  ``w4``            W4 encoder — **the control that decides everything.** Any
                    defence at W3 has to beat simply not going to W3, exactly as
                    the W8 control decided §13.
  ``w3``            W3 encoder, untouched — the problem
  ``w3_train_on_q`` train the student on the **W3-selected** subsets instead of
                    the full-precision ones. Not an attempt to preserve
                    selection: it accepts whatever the quantised selector picks
                    and matches the training condition to it. Cheap, and untested
                    anywhere in this project.
  ``w3_multiview``  train on subsets resampled every epoch, so the student is
                    robust to *any* selection rather than tuned to one. §18 found
                    this indistinguishable from controls at r=0.5; this is the
                    regime where subsets actually differ.
  ``w3_budget04``   W3 with the budget raised to r=0.4 — spend tokens instead of
                    bits. Reported with its realised token count so the trade is
                    visible rather than hidden.

The question is not "does a defence help against plain W3" — several will. It is
whether any of them reaches `w4`, which costs nothing to adopt.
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
import torch.nn.functional as F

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


def quantize_(model, bits):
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


def sample_subset(scores, sent_tokens, budget, sigma, rng):
    s = np.asarray(scores, float) + rng.normal(0.0, sigma, size=len(scores))
    return take_to_budget(list(np.argsort(-s, kind="stable")), sent_tokens, budget)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--wide-ratio", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms",
                    default="none,w4,w3,w3_train_on_q,w3_multiview,w3_budget04")
    ap.add_argument("--sigma", type=float, default=0.34)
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
    ap.add_argument("--outdir", default="results/parallel/e24_w3_defense")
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

    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from cspkd.teachers import TextDS, collate, sentence_embeddings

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
    ens = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=False)
    ev_tr = [sentence_evidence(np.tensordot(ens.weights[i].numpy(), ctr.sent_logits[i],
                                            axes=(0, 0)),
                               ens.probs[i].numpy(), multilabel=False)
             for i in range(len(train))]
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    # pipeline stage 3a: the scoring encoder is task-fine-tuned
    fm, etok = finetune(args.encoder, train, meta["n_labels"], device,
                        epochs=args.teacher_epochs, max_len=args.max_len, seed=args.seed)
    enc_fp = getattr(fm, "base_model", fm).eval()

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]

    def embed(model, exs):
        return [sentence_embeddings(model, etok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
                for e in exs]

    def extras(embs, lens):
        o = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            o.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                      np.array([pr.get(j, 0.0) for j in range(n)])))
        return o

    emb = {"fp": (embed(enc_fp, train), embed(enc_fp, test))}
    for b in (4, 3):
        qm = quantize_(copy.deepcopy(enc_fp), b)
        emb[f"w{b}"] = (embed(qm, train), embed(qm, test))
        del qm; torch.cuda.empty_cache()
    del fm, enc_fp
    torch.cuda.empty_cache()

    ex_fp_tr = extras(emb["fp"][0], sl_tr)
    head = fit_rank_head(emb["fp"][0], ev_tr, ex_fp_tr, epochs=args.head_epochs,
                         seed=args.seed)

    def sel(key, ratio):
        etr, ete = emb[key]
        xtr, xte = extras(etr, sl_tr), extras(ete, sl_te)
        s_tr = [np.asarray(head.score(etr[i], *xtr[i]), float) for i in range(len(train))]
        s_te = [np.asarray(head.score(ete[i], *xte[i]), float) for i in range(len(test))]
        btr = [int(round(ratio * sum(s))) for s in sl_tr]
        bte = [int(round(ratio * sum(s))) for s in sl_te]
        return (s_tr, s_te, btr, bte,
                [take_to_budget(list(np.argsort(-s_tr[i], kind="stable")), sl_tr[i], btr[i])
                 for i in range(len(train))],
                [take_to_budget(list(np.argsort(-s_te[i], kind="stable")), sl_te[i], bte[i])
                 for i in range(len(test))])

    y_tr, y_te = [e.label for e in train], np.asarray([e.label for e in test])

    def run(tr_texts, te_texts, resample=None):
        """Train and evaluate; `resample` regenerates the training view each epoch."""
        set_seed(args.seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.student, num_labels=meta["n_labels"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        n_steps = max(1, args.epochs * (len(train) // args.bs))
        sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1, total_iters=n_steps)
        model.train()
        for ep in range(args.epochs):
            texts = resample(ep) if resample is not None else tr_texts
            dl = DataLoader(TextDS(texts, y_tr, stok, args.max_len), batch_size=args.bs,
                            shuffle=True, collate_fn=collate(stok))
            for b in dl:
                b = {k: v.to(device) for k, v in b.items()}
                loss = F.cross_entropy(model(**b).logits, b["labels"])
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step()
        model.eval()
        pred = predict_logits(model, stok, te_texts, device, max_len=args.max_len).argmax(-1)
        tok = float(np.mean([len(stok(t, truncation=True,
                                      max_length=args.max_len)["input_ids"])
                             for t in te_texts]))
        del model; torch.cuda.empty_cache()
        return dict(accuracy=float(accuracy_score(y_te, pred) * 100),
                    macro_f1=float(f1_score(y_te, pred, average="macro", zero_division=0) * 100),
                    tokens_test=round(tok, 2))

    want = {a.strip() for a in args.arms.split(",")}
    res = {}
    fp = sel("fp", args.ratio)
    txt = lambda exs, k: [join(e.sentences, k[i]) for i, e in enumerate(exs)]  # noqa: E731

    if "none" in want:
        res["none"] = run([e.text for e in train], [e.text for e in test])
    if "w4" in want:
        s4 = sel("w4", args.ratio)
        res["w4"] = run(txt(train, s4[4]), txt(test, s4[5]))
    if want & {"w3", "w3_train_on_q", "w3_multiview"}:
        s3 = sel("w3", args.ratio)
    if "w3" in want:
        # the deployed failure mode: student trained on FP selections, served W3 ones
        res["w3"] = run(txt(train, fp[4]), txt(test, s3[5]))
    if "w3_train_on_q" in want:
        res["w3_train_on_q"] = run(txt(train, s3[4]), txt(test, s3[5]))
    if "w3_multiview" in want:
        rng = np.random.default_rng(args.seed)

        def resample(_ep):
            return [join(e.sentences,
                         sample_subset(s3[0][i], sl_tr[i], s3[2][i], args.sigma, rng))
                    for i, e in enumerate(train)]
        res["w3_multiview"] = run(None, txt(test, s3[5]), resample=resample)
    if "w3_budget04" in want:
        s3w = sel("w3", args.wide_ratio)
        res["w3_budget04"] = run(txt(train, s3w[4]), txt(test, s3w[5]))

    for k, v in res.items():
        LOGGER.info("  %-14s acc=%.2f tok=%.0f", k, v["accuracy"], v["tokens_test"])

    g = lambda k: res[k]["accuracy"] if k in res else None  # noqa: E731
    w4, w3 = g("w4"), g("w3")
    best_def, best_val = None, None
    for k in ("w3_train_on_q", "w3_multiview", "w3_budget04"):
        if g(k) is not None and (best_val is None or g(k) > best_val):
            best_def, best_val = k, g(k)
    save_json(dict(dataset=args.dataset, ratio=args.ratio, wide_ratio=args.wide_ratio,
                   seed=args.seed, n_train=len(train), n_test=len(test), arms=res,
                   w3_minus_w4=None if None in (w3, w4) else round(w3 - w4, 3),
                   best_defense=best_def,
                   best_defense_minus_w3=None if None in (best_val, w3)
                   else round(best_val - w3, 3),
                   best_defense_minus_w4=None if None in (best_val, w4)
                   else round(best_val - w4, 3),
                   runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
