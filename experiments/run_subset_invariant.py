"""E16 — Selection-invariant distillation: train for sufficiency, not for identity.

Gate 1 (§15) showed there is no single correct subset: at INT3 only ~29% of
documents keep their full-precision selection and accuracy is unchanged. So
preserving *which* sentences are chosen is not the objective. What is measurably
missing is sufficiency — across §5 the unpruned document beats every pruned
variant in 11 of 12 cells.

This tests whether training for sufficiency closes that gap. Two loss terms are
proposed for it and they are **not** equally new:

  ``full_to_subset``   D(p(y|S), p(y|D)). This is the draft's PruneDiff. It was
                       already measured over 63 cells in §6 at +0.05 with a sign
                       test of p=0.727, so it is included as a *reproduction and
                       control*, not as a contribution.
  ``subset_consistency`` D(p(y|S_a), p(y|S_b)) for two different subsets of the
                       same document at the same budget. This is the untested
                       term, and the one Gate 1's finding actually motivates: if
                       many subsets are equally valid, train the student to
                       agree across them rather than to reproduce one of them.

Arms:
  ``hard``     task loss only, trained on one fixed subset — the floor
  ``pd``       + full_to_subset (PruneDiff reproduction)
  ``sic``      + subset_consistency only  <- the new term, isolated
  ``sikd``     + both
  ``multi``    task loss on *resampled* subsets each epoch, no consistency term.
               The falsifier: if `sic` helps only because it exposes the student
               to several subsets, this control captures that without any
               invariance objective, and `sikd` must beat it to mean anything.
  ``none``     no pruning — the target the gap is measured against

Subsets are drawn at a matched token budget by perturbing the selector's scores,
which is exactly the perturbation quantisation was shown to cause, so the sampled
subsets are the ones a deployed low-bit selector would actually produce.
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
from cspkd.graph import _pagerank, build_knn_graph  # noqa: E402
from cspkd.salience import sentence_evidence  # noqa: E402
from cspkd.teachers import build_teacher_cache, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402

ARMS = ["none", "hard", "pd", "sic", "sikd", "multi",
        # augmentation controls for `multi`: it beat `none` by +1.2, and the
        # explanation offered ("several subsets = several training examples") does
        # not actually require the selector. These separate the three candidate
        # causes -- informed selection, shorter inputs, or just view diversity.
        "multi_random",   # same budget, sentences chosen at random each epoch
        "multi_full",     # resampled views of the FULL document (no budget at all)
        "multi_dropout"]  # full document with random sentences dropped, no scores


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


def sample_random_subset(sent_tokens, budget, rng):
    """A subset at the same token budget, chosen without looking at any score."""
    order = rng.permutation(len(sent_tokens)).tolist()
    return take_to_budget(order, sent_tokens, budget)


def sample_dropout(n, rng, p_drop=0.3):
    """Keep each sentence independently — view diversity with no budget control."""
    keep = [i for i in range(n) if rng.random() > p_drop]
    return keep or [int(rng.integers(n))]


def sample_subset(scores, sent_tokens, budget, sigma, rng):
    """A subset the deployed selector might plausibly produce.

    Scores are perturbed by Gaussian noise of scale `sigma` before ranking.
    sigma is set from the measured quantisation shift (§9), so the sampled
    subsets span the same neighbourhood a low-bit encoder explores rather than
    an arbitrary one.
    """
    s = np.asarray(scores, float) + rng.normal(0.0, sigma, size=len(scores))
    return take_to_budget(list(np.argsort(-s, kind="stable")), sent_tokens, budget)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--sigma", type=float, default=0.34,
                    help="score-perturbation scale for subset sampling; default is the "
                         "W4 shift measured in the quantisation sweep")
    ap.add_argument("--lam-pd", type=float, default=1.0)
    ap.add_argument("--lam-sic", type=float, default=1.0)
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/parallel/e16_subset_invariant")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.outdir / f"{args.dataset}__r{args.ratio}__sg{args.sigma}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}"); return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from sklearn.metrics import accuracy_score, f1_score
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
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

    def embed(exs):
        return [sentence_embeddings(enc, etok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, enc.config.hidden_size), np.float32)
                for e in exs]

    emb_tr, emb_te = embed(train), embed(test)
    del enc
    torch.cuda.empty_cache()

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
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)
    sc_tr = [np.asarray(head.score(emb_tr[i], *ex_tr[i]), float) for i in range(len(train))]
    sc_te = [np.asarray(head.score(emb_te[i], *ex_te[i]), float) for i in range(len(test))]
    b_tr = [int(round(args.ratio * sum(s))) for s in sl_tr]
    b_te = [int(round(args.ratio * sum(s))) for s in sl_te]

    base_tr = [take_to_budget(list(np.argsort(-sc_tr[i], kind="stable")), sl_tr[i], b_tr[i])
               for i in range(len(train))]
    base_te = [take_to_budget(list(np.argsort(-sc_te[i], kind="stable")), sl_te[i], b_te[i])
               for i in range(len(test))]
    y_tr = torch.tensor([e.label for e in train]).long()
    y_te = np.asarray([e.label for e in test])

    def enc_batch(texts):
        return stok(texts, padding=True, truncation=True, max_length=args.max_len,
                    return_tensors="pt").to(device)

    def run_arm(arm):
        set_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.student, num_labels=meta["n_labels"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        idx = np.arange(len(train))
        nsteps = max(1, args.epochs * (len(idx) // args.bs))
        sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1, total_iters=nsteps)
        need_full = arm in ("pd", "sikd")
        need_pair = arm in ("sic", "sikd")
        model.train()
        for ep in range(args.epochs):
            rng.shuffle(idx)
            tot = 0.0
            for b0 in range(0, len(idx) - args.bs + 1, args.bs):
                bi = idx[b0:b0 + args.bs]
                if arm == "multi":
                    sub = [sample_subset(sc_tr[i], sl_tr[i], b_tr[i], args.sigma, rng) for i in bi]
                elif arm == "multi_random":
                    sub = [sample_random_subset(sl_tr[i], b_tr[i], rng) for i in bi]
                elif arm == "multi_full":
                    sub = [list(range(len(train[i].sentences))) for i in bi]
                elif arm == "multi_dropout":
                    sub = [sample_dropout(len(train[i].sentences), rng) for i in bi]
                elif need_pair:
                    sub = [sample_subset(sc_tr[i], sl_tr[i], b_tr[i], args.sigma, rng) for i in bi]
                    sub_b = [sample_subset(sc_tr[i], sl_tr[i], b_tr[i], args.sigma, rng) for i in bi]
                else:
                    sub = [base_tr[i] for i in bi]
                txt = [join(train[i].sentences, k) for i, k in zip(bi, sub)]
                lg = model(**enc_batch(txt)).logits
                loss = F.cross_entropy(lg, y_tr[bi].to(device))
                if need_full:
                    with torch.no_grad():
                        lf = model(**enc_batch([train[i].text for i in bi])).logits
                    loss = loss + args.lam_pd * F.kl_div(
                        F.log_softmax(lg, -1), F.softmax(lf, -1), reduction="batchmean")
                if need_pair:
                    txt_b = [join(train[i].sentences, k) for i, k in zip(bi, sub_b)]
                    lb = model(**enc_batch(txt_b)).logits
                    # symmetric: neither subset is privileged as the reference
                    p, q = F.softmax(lg, -1), F.softmax(lb, -1)
                    m = 0.5 * (p + q)
                    js = 0.5 * (F.kl_div(m.log(), p, reduction="batchmean")
                                + F.kl_div(m.log(), q, reduction="batchmean"))
                    loss = loss + args.lam_sic * js
                    loss = loss + F.cross_entropy(lb, y_tr[bi].to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step()
                tot += float(loss.detach())
            LOGGER.info("    %s ep%d loss=%.4f", arm, ep + 1, tot / max(1, len(idx) // args.bs))

        model.eval()
        te_txt = ([e.text for e in test] if arm in ("none", "multi_full")
                  else [join(e.sentences, base_te[i]) for i, e in enumerate(test)])
        pred = predict_logits(model, stok, te_txt, device, max_len=args.max_len).argmax(-1)
        res = dict(accuracy=float(accuracy_score(y_te, pred) * 100),
                   macro_f1=float(f1_score(y_te, pred, average="macro", zero_division=0) * 100))
        # invariance is the mechanism, so measure it: agreement between predictions
        # on two independently sampled subsets of the same test document
        rng2 = np.random.default_rng(args.seed + 7)
        sa = [join(e.sentences, sample_subset(sc_te[i], sl_te[i], b_te[i], args.sigma, rng2))
              for i, e in enumerate(test)]
        sb = [join(e.sentences, sample_subset(sc_te[i], sl_te[i], b_te[i], args.sigma, rng2))
              for i, e in enumerate(test)]
        pa = predict_logits(model, stok, sa, device, max_len=args.max_len).argmax(-1)
        pb = predict_logits(model, stok, sb, device, max_len=args.max_len).argmax(-1)
        res["subset_pred_agreement"] = float((pa == pb).mean())
        res["acc_on_sampled_subset"] = float(accuracy_score(y_te, pa) * 100)
        del model
        torch.cuda.empty_cache()
        return res

    rows = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        if arm == "none":
            set_seed(args.seed)
            m = AutoModelForSequenceClassification.from_pretrained(
                args.student, num_labels=meta["n_labels"]).to(device)
            from torch.utils.data import DataLoader
            from cspkd.teachers import TextDS, collate
            dl = DataLoader(TextDS([e.text for e in train], [e.label for e in train],
                                   stok, args.max_len), batch_size=args.bs, shuffle=True,
                            collate_fn=collate(stok))
            opt = torch.optim.AdamW(m.parameters(), lr=args.lr)
            m.train()
            for _ in range(args.epochs):
                for b in dl:
                    b = {k: v.to(device) for k, v in b.items()}
                    loss = F.cross_entropy(m(**b).logits, b["labels"])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            m.eval()
            pred = predict_logits(m, stok, [e.text for e in test], device,
                                  max_len=args.max_len).argmax(-1)
            rows[arm] = dict(accuracy=float(accuracy_score(y_te, pred) * 100),
                             macro_f1=float(f1_score(y_te, pred, average="macro",
                                                     zero_division=0) * 100))
            del m; torch.cuda.empty_cache()
        else:
            rows[arm] = run_arm(arm)
        LOGGER.info("  %-6s acc=%.2f agree=%s", arm, rows[arm]["accuracy"],
                    rows[arm].get("subset_pred_agreement"))

    g = lambda a, f="accuracy": rows[a][f] if a in rows else None  # noqa: E731
    result = dict(dataset=args.dataset, ratio=args.ratio, seed=args.seed, sigma=args.sigma,
                  lam_pd=args.lam_pd, lam_sic=args.lam_sic,
                  n_train=len(train), n_test=len(test), arms=rows,
                  sic_minus_hard=(None if None in (g("sic"), g("hard"))
                                  else round(g("sic") - g("hard"), 3)),
                  sic_minus_multi=(None if None in (g("sic"), g("multi"))
                                   else round(g("sic") - g("multi"), 3)),
                  multi_minus_random=(None if None in (g("multi"), g("multi_random"))
                                      else round(g("multi") - g("multi_random"), 3)),
                  multi_minus_full=(None if None in (g("multi"), g("multi_full"))
                                    else round(g("multi") - g("multi_full"), 3)),
                  multi_minus_dropout=(None if None in (g("multi"), g("multi_dropout"))
                                       else round(g("multi") - g("multi_dropout"), 3)),
                  sikd_minus_pd=(None if None in (g("sikd"), g("pd"))
                                 else round(g("sikd") - g("pd"), 3)),
                  gap_to_none=(None if None in (g("sikd"), g("none"))
                               else round(g("sikd") - g("none"), 3)),
                  runtime_s=round(time.time() - t0, 1))
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
