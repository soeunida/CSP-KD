"""Reproduction baseline: four arms on the long-document benchmarks.

Only the long-document datasets are run, because the prunability audit showed
sentence-level pruning is a no-op on the short ones (SST-2 0.0% achievable
removal, MRPC 0.4%, AG News 0.5%). Reporting a "pruning" result where pruning
provably removes nothing would measure something other than the method.

Two setup choices depart from a literal reading of the paper, both because the
literal reading is not a coherent distillation experiment:

1. **Teachers are larger than the student and trained on more data.**
   The paper's own Table 1 lists teacher accuracies that only full-data training
   reaches, while the students train on 1.5k-3k sampled examples. If instead the
   teachers were fine-tuned on the very same small subset, they would be no more
   capable than the student and distillation would have nothing to transfer. We
   therefore give teachers a disjoint, larger pool (``--teacher-pool-mult``) and
   use BERT-base + RoBERTa-base as teachers with DistilBERT as the student.

2. **Pruned-input arms are evaluated on pruned inputs.**
   That is the configuration the efficiency claim is about.

Usage::

    python experiments/run_baseline.py --datasets imdb,newsgroups --seeds 42
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    GraphConfig, LossConfig, fuse, fuse_embeddings, prune_document,
    save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split                        # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import ARMS, TrainSpec, evaluate, prune_drift, train_arm  # noqa: E402

LOGGER = setup_logging()


def prune_split(cache, examples, ratio: float, gcfg: GraphConfig,
                tau: float, multilabel: bool):
    """Fuse teacher signals, prune every document, and report length stats."""
    tl = torch.from_numpy(cache.logits).float()
    ens = fuse(tl, tau=tau, multilabel=multilabel)
    texts, keeps, n_sent = [], [], []
    for i, ex in enumerate(examples):
        emb = torch.from_numpy(cache.sent_emb[i]).float()        # (M, N, d)
        if emb.shape[1] <= 1:
            texts.append(ex.text); keeps.append(1.0)
            n_sent.append(ex.n_sentences); continue
        h = fuse_embeddings(emb, ens.weights[i]).numpy()
        r = prune_document(h, ratio, gcfg)
        texts.append(" ".join(ex.sentences[j] for j in r.kept_idx))
        keeps.append(r.sentence_retention)
        n_sent.append(r.n_sentences)
    return texts, ens, {"sent_retention": float(np.mean(keeps)),
                        "avg_sentences": float(np.mean(n_sent))}


def token_stats(tok, full: List[str], pruned: List[str]) -> Dict[str, float]:
    tf = np.array([len(tok(t)["input_ids"]) for t in full], float)
    tp = np.array([len(tok(t)["input_ids"]) for t in pruned], float)
    return {"tokens_full": float(tf.mean()), "tokens_pruned": float(tp.mean()),
            "prune_ratio_pct": float(100.0 * (1 - tp.sum() / max(tf.sum(), 1.0)))}


def run_one(tag: str, seed: int, args) -> dict:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(tag, seed=seed)
    ml = meta["multilabel"]
    LOGGER.info("[%s seed=%d] train=%d test=%d labels=%d avg_sents=%.1f",
                tag, seed, len(train), len(test), meta["n_labels"],
                meta["avg_sentences"])

    # teachers get a larger, differently-seeded pool (see module docstring)
    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(tag, seed=seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    else:
        pool = train
    tids = [t.strip() for t in args.teachers.split(",")]

    t0 = time.time()
    cache_tr, handles = build_teacher_cache(
        tids, pool, train, meta["n_labels"], device, ml,
        epochs=args.teacher_epochs, max_len=args.max_len, seed=seed)
    cache_te, _ = build_teacher_cache(
        tids, pool, test, meta["n_labels"], device, ml,
        epochs=args.teacher_epochs, max_len=args.max_len, seed=seed,
        models=handles)
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    gcfg = GraphConfig(budget=args.budget)
    lcfg = LossConfig(tau=args.tau, multilabel=ml,
                      prunediff_anchor=args.prunediff_anchor)
    pr_tr, ens_tr, st_tr = prune_split(cache_tr, train, args.ratio, gcfg, args.tau, ml)
    pr_te, ens_te, st_te = prune_split(cache_te, test, args.ratio, gcfg, args.tau, ml)

    from transformers import AutoTokenizer
    stok = AutoTokenizer.from_pretrained(args.student)
    tstat = token_stats(stok, [e.text for e in test], pr_te)
    LOGGER.info("pruning: sent_retention=%.3f tokens %.0f -> %.0f (%.1f%% removed)",
                st_te["sent_retention"], tstat["tokens_full"],
                tstat["tokens_pruned"], tstat["prune_ratio_pct"])

    # free teacher weights before the student runs
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()

    res: Dict[str, dict] = {}
    for arm in args.arms.split(","):
        arm = arm.strip()
        spec = TrainSpec(arm=arm, epochs=args.epochs, lr=args.lr, bs=args.bs,
                         max_len=args.max_len, seed=seed)
        model, tok, hist = train_arm(
            args.student, spec, train, pr_tr,
            ens_tr.probs.numpy() if arm in ("kd", "csp_kd") else None,
            ens_tr.entropy.numpy() if arm in ("kd", "csp_kd") else None,
            meta["n_labels"], device, ml, lcfg)
        eval_texts = pr_te if arm in ("prune", "csp_kd") else [e.text for e in test]
        m = evaluate(model, tok, eval_texts, [e.label for e in test], device, ml,
                     args.max_len)
        m.pop("probs", None)
        m["prunediff_eval"] = prune_drift(model, tok, [e.text for e in test],
                                          pr_te, device, ml, args.max_len)
        m["history"] = hist
        m["eval_input"] = "pruned" if arm in ("prune", "csp_kd") else "full"
        res[arm] = m
        LOGGER.info("[%s] %s acc=%.4f macroF1=%.4f PD=%.4f (%s input)",
                    tag, arm, m["accuracy"], m["macro_f1"], m["prunediff_eval"],
                    m["eval_input"])
        model.to("cpu"); del model; torch.cuda.empty_cache()

    return {"dataset": tag, "seed": seed, "meta": meta,
            "teachers": tids, "student": args.student,
            "config": {"ratio": args.ratio, "budget": args.budget,
                       "tau": args.tau, "epochs": args.epochs,
                       "prunediff_anchor": args.prunediff_anchor,
                       "teacher_pool_mult": args.teacher_pool_mult},
            "pruning": {**st_te, **tstat},
            "teacher_disagreement": float(ens_te.disagreement.mean()),
            "teacher_entropy": float(ens_te.entropy.mean()),
            "arms": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="imdb,newsgroups,amazon")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--ratio", type=float, default=0.7)
    ap.add_argument("--budget", default="global", choices=["global", "per_cluster"])
    ap.add_argument("--prunediff-anchor", default="teacher_full",
                    choices=["teacher_full", "student_full"])
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out", default="baseline")
    args = ap.parse_args()

    rows = []
    for tag in args.datasets.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            try:
                rows.append(run_one(tag.strip(), seed, args))
            except Exception as e:
                LOGGER.exception("FAILED %s seed=%d", tag, seed)
                rows.append({"dataset": tag, "seed": seed,
                             "error": f"{type(e).__name__}: {e}"})
            out = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "results", f"{args.out}.json")
            save_json({"config": vars(args), "runs": rows}, out)
    print(f"\n# wrote results/{args.out}.json")


if __name__ == "__main__":
    main()
