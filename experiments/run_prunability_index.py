"""Z5 — can a corpus be told in advance whether pruning will help it?

Across this report, whether sentence pruning beats reading the whole document
has flipped entirely with the corpus: negative in every natural-corpus cell,
positive once documents were padded with off-topic text. That is useful only if
a practitioner can tell the two apart *before* training a student and measuring
`learned − none`, which costs a full run per corpus.

This computes a corpus statistic that needs no student and no training — only
teacher forward passes — and reports it next to the outcome already measured,
so the two can be compared:

  ``droppable``    the fraction of sentences whose removal leaves the teacher's
                   predicted label unchanged. High means the document carries
                   redundant or irrelevant text and a selector has something to
                   remove.
  ``load_top1``    how much of the teacher's confidence sits in the single most
                   important sentence. High means the evidence is localised,
                   which is the case a budget can exploit.
  ``gini``         inequality of per-sentence importance across the document.
                   A flat document has nothing to choose between; a peaked one
                   does.
  ``redundancy``   the share of sentences that are individually sufficient —
                   removing everything else still leaves the teacher's label.
                   Distinct from droppable: a document can be highly redundant
                   *and* highly droppable, and only the second predicts that a
                   budget helps.

The comparison is against `learned − none` from 3m/3q, which is the thing a
practitioner actually wants to predict. Three natural corpora and their
distractor-padded versions give six points — few, and reported as such, but
enough to see whether the ordering is even right.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import fuse, save_json, set_seed, setup_logging      # noqa: E402
from cspkd.data import (                                        # noqa: E402
    add_distractors, load_dataset_split, stratified_head,
)
from cspkd.teachers import build_teacher_cache                  # noqa: E402
from experiments.run_counterfactual_target import (             # noqa: E402
    teacher_probs_for_texts,
)

LOGGER = setup_logging()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-docs", type=int, default=150)
    ap.add_argument("--max-sent", type=int, default=20)
    ap.add_argument("--distractors", type=int, default=0)
    ap.add_argument("--distractor-source", default="newsgroups")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/prunability")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    ml = meta["multilabel"]
    docs = stratified_head(test, args.n_docs, args.seed)
    if args.distractors:
        src, _, _ = load_dataset_split(args.distractor_source, seed=args.seed)
        docs, _ = add_distractors(docs, args.distractors, seed=args.seed,
                                  mode="irrelevant", source=src)
        LOGGER.info("padded with %d off-topic sentences per document",
                    args.distractors)

    tids = [t.strip() for t in args.teachers.split(",")]
    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    else:
        pool = train
    _, handles = build_teacher_cache(tids, pool, train, meta["n_labels"],
                                     device, ml, epochs=args.teacher_epochs,
                                     max_len=args.max_len, seed=args.seed)
    for m, _ in handles:
        m.to(device)
    LOGGER.info("teachers ready")

    texts = [d.text for d in docs]
    base = teacher_probs_for_texts(handles, texts, device, ml, args.max_len).numpy()
    base_lab = base.argmax(-1)

    # one leave-one-out and one keep-one-only pass per sentence
    loo_req, keep_req, span = [], [], []
    for d in docs:
        n = min(d.n_sentences, args.max_sent)
        span.append((len(loo_req), n))
        for j in range(n):
            loo_req.append(" ".join(d.sentences[k] for k in range(n) if k != j)
                           or d.sentences[0])
            keep_req.append(d.sentences[j])
    t0 = time.time()
    p_loo = teacher_probs_for_texts(handles, loo_req, device, ml, args.max_len).numpy()
    p_keep = teacher_probs_for_texts(handles, keep_req, device, ml, args.max_len).numpy()
    LOGGER.info("%d leave-one-out and %d keep-one passes in %.0fs",
                len(loo_req), len(keep_req), time.time() - t0)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()

    drop, top1, gini, redun, imp_all = [], [], [], [], []
    for i, (off, n) in enumerate(span):
        if n < 2:
            continue
        lo = p_loo[off:off + n]
        ke = p_keep[off:off + n]
        y = base_lab[i]
        # droppable: removing this sentence leaves the label alone
        drop.append(float(np.mean(lo.argmax(-1) == y)))
        # individually sufficient: this sentence alone gives the label
        redun.append(float(np.mean(ke.argmax(-1) == y)))
        # importance = how far the prediction moves when the sentence goes
        imp = np.abs(base[i][y] - lo[:, y])
        s = imp.sum()
        if s <= 1e-12:
            top1.append(0.0); gini.append(0.0)
        else:
            w = np.sort(imp / s)
            top1.append(float(w[-1]))
            k = np.arange(1, n + 1)
            gini.append(float((2 * (k * w).sum()) / (n * w.sum()) - (n + 1) / n))
        imp_all.append(float(imp.mean()))

    out = {
        "config": vars(args), "n_docs": len(drop),
        "sentences_per_doc": float(np.mean([d.n_sentences for d in docs])),
        "droppable": float(np.mean(drop)),
        "individually_sufficient": float(np.mean(redun)),
        "load_top1": float(np.mean(top1)),
        "gini": float(np.mean(gini)),
        "mean_importance": float(np.mean(imp_all)),
    }
    LOGGER.info("%s%s: droppable %.3f | individually sufficient %.3f | "
                "top-1 load %.3f | gini %.3f",
                args.dataset, f" +{args.distractors}dis" if args.distractors else "",
                out["droppable"], out["individually_sufficient"],
                out["load_top1"], out["gini"])

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, args.out,
                     f"{args.dataset}__d{args.distractors}__s{args.seed}"
                     f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    save_json(out, p)
    print(f"# wrote {p}")


if __name__ == "__main__":
    main()
