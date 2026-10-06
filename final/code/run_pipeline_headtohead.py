"""E25 — The reduced pipeline against the draft, end to end.

Every finding so far is per-stage. This assembles them into one configuration
and measures it against the draft's, which is the comparison a paper actually
has to make.

  ``draft``     CSP-KD as written: entropy-weighted teacher fusion, generic
                sentence encoder, k-NN graph + Louvain + PageRank selection,
                two-stage schedule with PruneDiff.
  ``reduced``   what survived its controls: a **task-fine-tuned student-sized**
                encoder (§22, the one change that cleared its gate), scores from
                the evidence-trained head, top-k under a token budget, hard-label
                training. No fusion (§4), no clustering (§10), no PruneDiff or
                two-stage schedule (§6).
  ``reduced_generic`` the same, but with the generic encoder — isolates how much
                of the reduction's result is stage 3a rather than the removals.
  ``none``      no pruning, the arm that won most cells in §5.

Both accuracy and the selection cost are reported, because the reductions remove
compute as well as parameters: Louvain, the fusion pass and the PruneDiff forward
all disappear. A reduced pipeline that matches the draft on accuracy while
costing less is the defensible claim; matching on both would only mean the extra
machinery was inert.
"""
from __future__ import annotations

import argparse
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
from cspkd.graph import _pagerank, build_knn_graph, prune_document  # noqa: E402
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratios", default="0.5,0.3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default="none,draft,reduced_generic,reduced")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/parallel/e25_pipeline")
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

    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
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
    ens = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=False)
    ev_tr = [sentence_evidence(np.tensordot(ens.weights[i].numpy(), ctr.sent_logits[i],
                                            axes=(0, 0)),
                               ens.probs[i].numpy(), multilabel=False)
             for i in range(len(train))]
    # the draft distils from the entropy-weighted ensemble at temperature tau
    p_ens = torch.softmax(torch.from_numpy(ctr.logits).float() / args.tau, -1)
    H = -(p_ens * p_ens.clamp_min(1e-12).log()).sum(-1)
    w = (1.0 / (H + 1e-8)); w = w / w.sum(1, keepdim=True)
    soft_tr = (w.unsqueeze(-1) * p_ens).sum(1)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    stok = AutoTokenizer.from_pretrained(args.student)
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]

    encs = {}
    if {"draft", "reduced_generic"} & set(args.arms.split(",")):
        g = AutoModel.from_pretrained(args.encoder).to(device).eval()
        encs["generic"] = (g, AutoTokenizer.from_pretrained(args.encoder))
    if "reduced" in args.arms:
        LOGGER.info("stage 3a: fine-tuning the scoring encoder")
        fm, ftok = finetune(args.encoder, train, meta["n_labels"], device,
                            epochs=args.teacher_epochs, max_len=args.max_len, seed=args.seed)
        encs["ft"] = (getattr(fm, "base_model", fm).eval(), ftok)

    def embed(key, exs):
        m, tk = encs[key]
        return [sentence_embeddings(m, tk, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, m.config.hidden_size), np.float32)
                for e in exs]

    emb = {k: (embed(k, train), embed(k, test)) for k in encs}
    gcfg = GraphConfig(budget="global")

    def extras(embs, lens):
        o = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            gr, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(gr, gcfg)
            o.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                      np.array([pr.get(j, 0.0) for j in range(n)])))
        return o

    heads = {}
    for k in emb:
        xtr = extras(emb[k][0], sl_tr)
        heads[k] = (fit_rank_head(emb[k][0], ev_tr, xtr, epochs=args.head_epochs,
                                  seed=args.seed), xtr)

    y_tr = [e.label for e in train]
    y_te = np.asarray([e.label for e in test])

    def train_arm(tr_texts, te_texts, soft=None, prunediff_full=None):
        set_seed(args.seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.student, num_labels=meta["n_labels"]).to(device)
        ds = TextDS(tr_texts, list(range(len(tr_texts))), stok, args.max_len)
        dl = DataLoader(ds, batch_size=args.bs, shuffle=True, collate_fn=collate(stok))
        yt = torch.tensor(y_tr).long()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1,
                                                total_iters=max(1, args.epochs * len(dl)))
        model.train()
        for _ in range(args.epochs):
            for b in dl:
                idx = b.pop("labels").long()
                b = {k: v.to(device) for k, v in b.items()}
                lg = model(**b).logits
                loss = F.cross_entropy(lg, yt[idx].to(device))
                if soft is not None:
                    loss = loss + (args.tau ** 2) * F.kl_div(
                        F.log_softmax(lg / args.tau, -1), soft[idx].to(device),
                        reduction="batchmean")
                if prunediff_full is not None:
                    fe = stok([prunediff_full[j] for j in idx.tolist()], padding=True,
                              truncation=True, max_length=args.max_len,
                              return_tensors="pt").to(device)
                    with torch.no_grad():
                        lf = model(**fe).logits
                    loss = loss + args.gamma * F.kl_div(
                        F.log_softmax(lg, -1), F.softmax(lf, -1), reduction="batchmean")
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step()
        model.eval()
        pred = predict_logits(model, stok, te_texts, device, max_len=args.max_len).argmax(-1)
        tk = float(np.mean([len(stok(t, truncation=True,
                                     max_length=args.max_len)["input_ids"])
                            for t in te_texts]))
        del model; torch.cuda.empty_cache()
        return dict(accuracy=float(accuracy_score(y_te, pred) * 100),
                    macro_f1=float(f1_score(y_te, pred, average="macro", zero_division=0) * 100),
                    tokens_test=round(tk, 2))

    want = [a.strip() for a in args.arms.split(",")]
    cells = {}
    for r in [float(x) for x in args.ratios.split(",")]:
        b_tr = [int(round(r * sum(s))) for s in sl_tr]
        b_te = [int(round(r * sum(s))) for s in sl_te]
        res, sel_ms = {}, {}

        def topk(key):
            h, xtr = heads[key]
            xte = extras(emb[key][1], sl_te)
            t0s = time.perf_counter()
            s_tr = [np.asarray(h.score(emb[key][0][i], *xtr[i]), float) for i in range(len(train))]
            s_te = [np.asarray(h.score(emb[key][1][i], *xte[i]), float) for i in range(len(test))]
            ktr = [take_to_budget(list(np.argsort(-s_tr[i], kind="stable")), sl_tr[i], b_tr[i])
                   for i in range(len(train))]
            kte = [take_to_budget(list(np.argsort(-s_te[i], kind="stable")), sl_te[i], b_te[i])
                   for i in range(len(test))]
            ms = (time.perf_counter() - t0s) * 1000 / max(1, len(train) + len(test))
            return ktr, kte, ms

        if "none" in want:
            res["none"] = train_arm([e.text for e in train], [e.text for e in test])
        if "draft" in want:
            t0s = time.perf_counter()
            ktr = [prune_document(emb["generic"][0][i], r, gcfg).kept_idx for i in range(len(train))]
            kte = [prune_document(emb["generic"][1][i], r, gcfg).kept_idx for i in range(len(test))]
            sel_ms["draft"] = (time.perf_counter() - t0s) * 1000 / max(1, len(train) + len(test))
            res["draft"] = train_arm([join(e.sentences, ktr[i]) for i, e in enumerate(train)],
                                     [join(e.sentences, kte[i]) for i, e in enumerate(test)],
                                     soft=soft_tr,
                                     prunediff_full=[e.text for e in train])
        for arm, key in (("reduced_generic", "generic"), ("reduced", "ft")):
            if arm in want and key in heads:
                ktr, kte, ms = topk(key)
                sel_ms[arm] = ms
                res[arm] = train_arm([join(e.sentences, ktr[i]) for i, e in enumerate(train)],
                                     [join(e.sentences, kte[i]) for i, e in enumerate(test)])
        for k, v in res.items():
            LOGGER.info("  r=%.2f %-16s acc=%.2f tok=%.0f sel=%.2fms", r, k,
                        v["accuracy"], v["tokens_test"], sel_ms.get(k, 0.0))
        g = lambda k: res[k]["accuracy"] if k in res else None  # noqa: E731
        cells[str(r)] = dict(arms=res, selection_ms_per_doc={k: round(v, 3)
                                                             for k, v in sel_ms.items()},
                             reduced_minus_draft=(None if None in (g("reduced"), g("draft"))
                                                  else round(g("reduced") - g("draft"), 3)),
                             ft_minus_generic=(None if None in (g("reduced"), g("reduced_generic"))
                                               else round(g("reduced") - g("reduced_generic"), 3)),
                             reduced_minus_none=(None if None in (g("reduced"), g("none"))
                                                 else round(g("reduced") - g("none"), 3)))

    save_json(dict(dataset=args.dataset, seed=args.seed,
                   ratios=[float(x) for x in args.ratios.split(",")],
                   n_train=len(train), n_test=len(test), cells=cells,
                   runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "arms"}
                      for k, v in cells.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
