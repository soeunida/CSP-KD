"""E4 — Do the two-stage schedule and the PruneDiff regulariser earn their place?

These are the two remaining core claims of the draft that nothing else here
tests. Both are cheap to falsify and neither has been isolated:

  s1_only      Stage 1 only: KD on full inputs, then evaluate on pruned inputs.
               The "train on full, deploy on condensed" strawman.
  s2_only      One stage: train directly on pruned inputs with KD. No Stage 1.
  two_stage    Stage 1 then Stage 2, no PruneDiff. Isolates the *schedule*.
  prunediff    Two stages + PruneDiff at fixed gamma. The draft's method.
  prunediff_ad Two stages + PruneDiff with the adaptive alpha/gamma of Sec. 4.4.

Reading the columns: `two_stage - s2_only` is what the schedule buys;
`prunediff - two_stage` is what the consistency loss buys; `prunediff_ad -
prunediff` is what adaptive weighting buys. The draft asserts all three are
positive but never separates them, and its ablation figure compares only
Baseline / KD / Prune / KD+Prune, which cannot attribute a gain to any of them.

Self-contained by design: the losses are re-implemented here from the equations
in the draft rather than imported, so this runs unaffected by the concurrent
refactor of the core loss/trainer modules.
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cspkd.data import load_dataset_split  # noqa: E402
from cspkd.teachers import TextDS, collate, finetune, predict_logits, sentence_embeddings  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402

ARMS = ["s1_only", "s2_only", "two_stage", "prunediff", "prunediff_ad"]


def build_pruned(examples, encoder_id, ratio, device, gcfg):
    from cspkd.graph import prune_document
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(encoder_id)
    enc = AutoModel.from_pretrained(encoder_id).to(device).eval()
    out = []
    for e in examples:
        if not e.sentences:
            out.append(e.text); continue
        emb = sentence_embeddings(enc, tok, e.sentences, device, max_len=128)
        keep = prune_document(emb, ratio, gcfg, min_sentences=1).kept_idx
        out.append(" ".join(e.sentences[i] for i in keep) or e.text)
    del enc
    torch.cuda.empty_cache()
    return out


class Pair(torch.utils.data.Dataset):
    """Yields (full text, pruned text, gold label, row index) for PruneDiff."""

    def __init__(self, full, pruned, labels):
        self.full, self.pruned, self.labels = list(full), list(pruned), list(labels)

    def __len__(self):
        return len(self.full)

    def __getitem__(self, i):
        return dict(full=self.full[i], pruned=self.pruned[i], y=self.labels[i], idx=i)


def pair_collate(tok, max_len):
    def f(batch):
        enc_f = tok([b["full"] for b in batch], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt")
        enc_p = tok([b["pruned"] for b in batch], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt")
        return (enc_f, enc_p,
                torch.tensor([b["y"] for b in batch]).long(),
                torch.tensor([b["idx"] for b in batch]).long())
    return f


def run_stage(model, tok, texts_full, texts_pruned, labels, tgt, device, args,
              epochs, on_pruned: bool, use_prunediff: bool, adaptive: bool,
              teacher_entropy=None):
    """One training stage. `on_pruned` selects which view the student is fit on."""
    dl = DataLoader(Pair(texts_full, texts_pruned, labels), batch_size=args.bs,
                    shuffle=True, collate_fn=pair_collate(tok, args.max_len))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1,
                                              total_iters=max(1, epochs * len(dl)))
    tau, drift_ma = args.tau, 0.0
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for enc_f, enc_p, y, idx in dl:
            enc_f = {k: v.to(device) for k, v in enc_f.items()}
            enc_p = {k: v.to(device) for k, v in enc_p.items()}
            y = y.to(device)

            lg_in = model(**(enc_p if on_pruned else enc_f)).logits
            loss = F.cross_entropy(lg_in, y)

            # alpha_t = alpha_base / (1 + beta * mean teacher entropy)  -- Eq. (18)
            alpha = args.alpha
            if adaptive and teacher_entropy is not None:
                h = float(teacher_entropy[idx].mean())
                alpha = float(np.clip(args.alpha / (1.0 + args.beta * h), 0.5, 2.0))
            if tgt is not None:
                loss = loss + alpha * (tau ** 2) * F.kl_div(
                    F.log_softmax(lg_in / tau, -1), tgt[idx].to(device),
                    reduction="batchmean")

            if use_prunediff:
                # KL(p_s(x_pruned) || p_s(x)); the full-input branch is detached
                # so the pruned prediction is pulled toward the full one.
                lg_p = lg_in if on_pruned else model(**enc_p).logits
                with torch.no_grad():
                    lg_f = model(**enc_f).logits
                pd = F.kl_div(F.log_softmax(lg_f, -1),
                              F.softmax(lg_p, -1), reduction="batchmean")
                drift_ma = args.ma * drift_ma + (1 - args.ma) * float(pd.detach())
                gamma = args.gamma
                if adaptive:
                    gamma = float(np.clip(args.gamma * np.exp(args.lam * drift_ma), 0.1, 1.0))
                loss = loss + gamma * pd

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss.detach())
        LOGGER.info("    epoch %d/%d loss=%.4f", ep + 1, epochs, tot / max(1, len(dl)))
    return model


def evaluate(model, tok, texts, labels, device, max_len):
    from sklearn.metrics import accuracy_score, f1_score

    lg = predict_logits(model, tok, texts, device, max_len=max_len)
    pred, y = lg.argmax(-1), np.asarray(labels)
    return dict(accuracy=float(accuracy_score(y, pred) * 100),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0) * 100))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--teachers", default="bert-base-uncased,distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--ma", type=float, default=0.9)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out-dir", default="results/parallel/e4_prunediff")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.out_dir / f"{args.dataset}__r{args.ratio}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from cspkd.config import GraphConfig
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    gcfg = GraphConfig(seed=args.seed)
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if meta["multilabel"]:
        print("multilabel unsupported here"); return 0

    teacher_ids = [t.strip() for t in args.teachers.split(",") if t.strip()]
    cache = root / "cache/teacher_logits"
    cache.mkdir(parents=True, exist_ok=True)
    ck = cache / f"{args.dataset}_s{args.seed}_{'-'.join(t.split('/')[-1] for t in teacher_ids)}_e{args.teacher_epochs}.npz"
    if ck.exists():
        z = np.load(ck); tr_logits = z["train"]
        LOGGER.info("teacher cache hit")
    else:
        tr = []
        for mid in teacher_ids:
            LOGGER.info("fine-tuning teacher %s", mid)
            m, tk = finetune(mid, train, meta["n_labels"], device, epochs=args.teacher_epochs,
                             max_len=args.max_len, seed=args.seed)
            tr.append(predict_logits(m, tk, [e.text for e in train], device, max_len=args.max_len))
            te_l = predict_logits(m, tk, [e.text for e in test], device, max_len=args.max_len)
            del m; torch.cuda.empty_cache()
        tr_logits = np.stack(tr, 1)
        np.savez_compressed(ck, train=tr_logits, test=np.stack([te_l], 1))

    # entropy-weighted ensemble target (the paper's default supervision)
    p = torch.softmax(torch.from_numpy(tr_logits).float() / args.tau, -1)
    H = -(p * p.clamp_min(1e-12).log()).sum(-1)
    w = (1.0 / (H + 1e-8)); w = w / w.sum(1, keepdim=True)
    tgt = (w.unsqueeze(-1) * p).sum(1)
    mean_H = H.mean(1)

    LOGGER.info("pruning inputs at r=%.2f", args.ratio)
    pr_train = build_pruned(train, args.encoder, args.ratio, device, gcfg)
    pr_test = build_pruned(test, args.encoder, args.ratio, device, gcfg)

    full_train = [e.text for e in train]
    full_test = [e.text for e in test]
    y_train = [e.label for e in train]
    y_test = [e.label for e in test]

    stok = AutoTokenizer.from_pretrained(args.student)
    rows = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        LOGGER.info("=== arm %s ===", arm)
        set_seed(args.seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.student, num_labels=meta["n_labels"]).to(device)

        if arm == "s1_only":
            run_stage(model, stok, full_train, pr_train, y_train, tgt, device, args,
                      args.epochs * 2, on_pruned=False, use_prunediff=False, adaptive=False)
        elif arm == "s2_only":
            run_stage(model, stok, full_train, pr_train, y_train, tgt, device, args,
                      args.epochs * 2, on_pruned=True, use_prunediff=False, adaptive=False)
        else:
            run_stage(model, stok, full_train, pr_train, y_train, tgt, device, args,
                      args.epochs, on_pruned=False, use_prunediff=False, adaptive=False)
            run_stage(model, stok, full_train, pr_train, y_train, tgt, device, args,
                      args.epochs, on_pruned=True,
                      use_prunediff=arm.startswith("prunediff"),
                      adaptive=(arm == "prunediff_ad"), teacher_entropy=mean_H)

        model.eval()
        rows[arm] = dict(
            pruned=evaluate(model, stok, pr_test, y_test, device, args.max_len),
            full=evaluate(model, stok, full_test, y_test, device, args.max_len),
        )
        LOGGER.info("  %s: pruned acc=%.2f | full acc=%.2f", arm,
                    rows[arm]["pruned"]["accuracy"], rows[arm]["full"]["accuracy"])
        del model
        torch.cuda.empty_cache()

    result = dict(dataset=args.dataset, ratio=args.ratio, seed=args.seed,
                  teachers=teacher_ids, student=args.student,
                  n_train=len(train), n_test=len(test),
                  arms=rows, runtime_s=round(time.time() - t0, 1))
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
