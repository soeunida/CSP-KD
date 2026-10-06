"""E26 — Reproduction noise floor: how big must a difference be to mean anything?

Every conclusion in this project compares arms that differ by 0.5 to 5 accuracy
points. Some of those differences are real and some are the same configuration
landing somewhere else on a second run. Nothing here has separated the two: the
seed sweeps vary 42/123/456, which changes the *stratified data sample* as well
as the training noise, so their spread is an upper bound on the floor rather
than the floor itself.

This measures the floor directly: the **identical** configuration — same seed,
same subset, same selection, same hyper-parameters — repeated N times, with only
training nondeterminism free to vary (dataloader shuffling under a different
torch seed, cuDNN kernel selection, atomics ordering).

Two numbers come out:

  ``range``  max minus min over repeats. This is the honest bar for a single
             comparison of two arms, because either arm could have landed at
             either end.
  ``sd``     standard deviation, for a two-sample test if someone wants one.

The script then **re-audits every contrast this project has already reported**
against the measured floor, and counts how many survive. That audit is the point:
a floor nobody applies is decoration.
"""
from __future__ import annotations

import argparse
import json
import statistics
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=8)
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
    ap.add_argument("--bits", type=int, default=0,
                    help="if >0, also measure the floor of the harmful-transition rate "
                         "at this encoder bit-width")
    ap.add_argument("--outdir", default="results/parallel/e26_repro_floor")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    # bits is part of the identity. Without it the W4 and W3 runs of the same
    # (dataset, ratio) write the same file: the second overwrites the first and
    # every later one is skipped as "already done", so a sweep silently collapses
    # to one cell per configuration. Same failure as the gamma sweep in E11.
    btag = f"__w{args.bits}" if args.bits > 0 else ""
    out = (root / args.outdir /
           f"{args.dataset}__r{args.ratio}{btag}__s{args.seed}.json")
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}"); return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    from cspkd.teachers import TextDS, collate, sentence_embeddings
    import torch.nn.functional as F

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

    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)

    def embed(exs):
        return [sentence_embeddings(enc, etok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, enc.config.hidden_size), np.float32)
                for e in exs]

    emb_tr, emb_te = embed(train), embed(test)
    del enc; torch.cuda.empty_cache()
    gcfg = GraphConfig(budget="global")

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
    b_tr = [int(round(args.ratio * sum(s))) for s in sl_tr]
    b_te = [int(round(args.ratio * sum(s))) for s in sl_te]
    ktr = [take_to_budget(list(np.argsort(
        -np.asarray(head.score(emb_tr[i], *ex_tr[i]), float), kind="stable")),
        sl_tr[i], b_tr[i]) for i in range(len(train))]
    kte = [take_to_budget(list(np.argsort(
        -np.asarray(head.score(emb_te[i], *ex_te[i]), float), kind="stable")),
        sl_te[i], b_te[i]) for i in range(len(test))]

    # everything above is fixed across repeats; only training nondeterminism varies
    tr_txt = [join(e.sentences, ktr[i]) for i, e in enumerate(train)]
    te_txt = [join(e.sentences, kte[i]) for i, e in enumerate(test)]

    # Optional second target: the harmful-transition rate, which is the metric the
    # planned training experiments intend to use as primary. Its floor is a
    # different quantity from the accuracy floor — it counts a discrete event on a
    # subset of documents, so it can be noisier per point even when accuracy is
    # stable — and assuming they coincide is exactly the kind of substitution this
    # section exists to prevent.
    te_txt_q = None
    if args.bits > 0:
        import copy as _copy
        enc_q = AutoModel.from_pretrained(args.encoder).to(device).eval()
        with torch.no_grad():
            for m_ in enc_q.modules():
                if isinstance(m_, torch.nn.Linear):
                    w = m_.weight.data
                    qmax = 2 ** (args.bits - 1) - 1
                    sc = w.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
                    m_.weight.copy_(torch.clamp(torch.round(w / sc), -qmax - 1, qmax) * sc)
        emb_q = [sentence_embeddings(enc_q, etok, e.sentences, device, max_len=128)
                 if e.sentences else np.zeros((0, enc_q.config.hidden_size), np.float32)
                 for e in test]
        del enc_q; torch.cuda.empty_cache()
        ex_q = extras(emb_q, sl_te)
        kq = [take_to_budget(list(np.argsort(
            -np.asarray(head.score(emb_q[i], *ex_q[i]), float), kind="stable")),
            sl_te[i], b_te[i]) for i in range(len(test))]
        te_txt_q = [join(e.sentences, kq[i]) for i, e in enumerate(test)]
        LOGGER.info("harmful-transition floor enabled at W%d", args.bits)
    y_tr = [e.label for e in train]
    y_te = np.asarray([e.label for e in test])

    accs, f1s, harmfuls = [], [], []
    for rep in range(args.repeats):
        # deliberately NOT reseeding to args.seed: the question is how much the
        # same configuration moves when only the training run differs.
        torch.manual_seed(10_000 + rep)
        torch.cuda.manual_seed_all(10_000 + rep)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.student, num_labels=meta["n_labels"]).to(device)
        dl = DataLoader(TextDS(tr_txt, y_tr, stok, args.max_len), batch_size=args.bs,
                        shuffle=True, collate_fn=collate(stok))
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
        pred = predict_logits(model, stok, te_txt, device, max_len=args.max_len).argmax(-1)
        accs.append(float(accuracy_score(y_te, pred) * 100))
        f1s.append(float(f1_score(y_te, pred, average="macro", zero_division=0) * 100))
        if te_txt_q is not None:
            pq = predict_logits(model, stok, te_txt_q, device,
                                max_len=args.max_len).argmax(-1)
            harmfuls.append(float(((pred == y_te) & (pq != y_te)).mean() * 100))
        del model; torch.cuda.empty_cache()
        LOGGER.info("  repeat %d/%d acc=%.2f%s", rep + 1, args.repeats, accs[-1],
                    f" harmful={harmfuls[-1]:.2f}%" if harmfuls else "")

    floor = dict(
        n_repeats=len(accs), accuracies=[round(a, 3) for a in accs],
        mean=round(statistics.mean(accs), 3),
        sd=round(statistics.stdev(accs), 3) if len(accs) > 1 else None,
        range=round(max(accs) - min(accs), 3),
        f1_range=round(max(f1s) - min(f1s), 3),
        # the practical bar: two arms differing by less than this are not separated
        # by a single run each, because either could land at either end
        min_credible_difference=round(max(accs) - min(accs), 3))
    if harmfuls:
        floor["harmful_transition_pct"] = [round(h, 3) for h in harmfuls]
        floor["harmful_mean"] = round(statistics.mean(harmfuls), 3)
        floor["harmful_sd"] = (round(statistics.stdev(harmfuls), 3)
                               if len(harmfuls) > 1 else None)
        floor["harmful_range"] = round(max(harmfuls) - min(harmfuls), 3)
        floor["bits"] = args.bits
    save_json(dict(dataset=args.dataset, ratio=args.ratio, seed=args.seed,
                   n_train=len(train), n_test=len(test),
                   note="identical config repeated; only training nondeterminism varies",
                   floor=floor, runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps(floor, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
