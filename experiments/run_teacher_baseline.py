"""E1 — Is the draft's baseline table (Table 3) reachable under its own setup?

Every Delta in the main results table is measured against these baselines, so if
the baseline row is wrong, every Delta is unanchored. The draft trains on
stratified subsets (AG News 1,500 / MNLI 3,000 / ...) but its teacher accuracies
(BERT-base MNLI 84.6, SST-2 93.5) are the *published full-data* GLUE numbers.
Those are different objects. This script measures what the stated setup actually
produces, and — for the same cell — what full-data training produces, so the gap
is attributable rather than asserted.

One cell = (dataset, model, train_size, seed). Written to its own JSON so the
queue can resume and so no two GPUs collide.

  python run_teacher_baseline.py --dataset ag_news --model bert-base-uncased \
      --train-size paper --seed 42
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

from cspkd.data import SPECS, load_dataset_split  # noqa: E402
from cspkd.teachers import finetune, predict_logits  # noqa: E402
from cspkd.utils import save_json, set_seed, setup_logging  # noqa: E402

# The draft's Table 3, transcribed verbatim. "--" cells are absent there.
PAPER_TABLE = {
    "bert-base-uncased": dict(mnli=84.6, mrpc=88.9, sst2=93.5, ag_news=94.9,
                              amazon=94.9, reuters=88.0, dbpedia=99.2),
    "bert-large-uncased": dict(mnli=86.7, mrpc=89.3, sst2=94.9, ag_news=95.7,
                               amazon=95.4, reuters=88.7, dbpedia=99.3),
    "roberta-base": dict(mnli=87.6, mrpc=90.2, sst2=95.3, ag_news=95.3,
                         amazon=95.0, reuters=89.3, dbpedia=99.4),
    "distilbert-base-uncased": dict(mnli=82.2, mrpc=87.5, sst2=85.3, ag_news=92.1,
                                    amazon=91.2, newsgroups=82.3, reuters=85.0,
                                    dbpedia=96.9),
    "distilroberta-base": dict(mnli=84.6, mrpc=88.5, sst2=84.9, ag_news=91.2,
                               amazon=90.8, newsgroups=81.7, reuters=84.7,
                               dbpedia=96.6),
}


def n_params(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def evaluate(model, tok, examples, device, multilabel, max_len):
    from sklearn.metrics import accuracy_score, f1_score

    logits = predict_logits(model, tok, [e.text for e in examples], device,
                            max_len=max_len)
    y = np.asarray([e.label for e in examples])
    if multilabel:
        pred = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)
        return dict(accuracy=float((pred == y).mean() * 100),
                    macro_f1=float(f1_score(y, pred, average="macro",
                                            zero_division=0) * 100))
    pred = logits.argmax(-1)
    return dict(accuracy=float(accuracy_score(y, pred) * 100),
                macro_f1=float(f1_score(y, pred, average="macro",
                                        zero_division=0) * 100))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SPECS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=42)
    # "paper" = the draft's own stratified subset; "full" = the whole train split
    # (capped by --full-cap so a 3.9M-row corpus stays runnable).
    ap.add_argument("--train-size", default="paper", choices=["paper", "full"])
    ap.add_argument("--full-cap", type=int, default=50000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out-dir", default="results/parallel/e1_baseline")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.out_dir / f"{args.dataset}__{args.model.split('/')[-1]}__{args.train_size}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    n_paper = len(train)

    if args.train_size == "full":
        # Re-load without the stratified cap by temporarily raising n_train.
        # SPECS is module-level state, so restore it immediately afterwards.
        spec = SPECS[args.dataset]
        saved = spec["n_train"]
        spec["n_train"] = args.full_cap
        try:
            train, _, _ = load_dataset_split(args.dataset, seed=args.seed)
        finally:
            spec["n_train"] = saved

    model, tok = finetune(args.model, train, meta["n_labels"], device,
                          multilabel=meta["multilabel"], epochs=args.epochs,
                          lr=args.lr, bs=args.bs, max_len=args.max_len,
                          seed=args.seed)
    scores = evaluate(model, tok, test, device, meta["multilabel"], args.max_len)

    claim = PAPER_TABLE.get(args.model.split("/")[-1], {}).get(args.dataset)
    row = dict(
        dataset=args.dataset, model=args.model, train_size=args.train_size,
        seed=args.seed, n_train=len(train), n_train_paper=n_paper,
        n_test=len(test), n_labels=meta["n_labels"],
        params_M=round(n_params(model), 1),
        epochs=args.epochs, lr=args.lr, bs=args.bs, max_len=args.max_len,
        paper_claim=claim,
        delta_vs_paper=None if claim is None else round(scores["accuracy"] - claim, 2),
        runtime_s=round(time.time() - t0, 1),
        **scores,
    )
    save_json(row, out)
    print(json.dumps(row, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
