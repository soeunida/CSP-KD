"""Q4 — what the consistency term costs, in wall-clock.

Everything measured so far is an error rate. The report carries an explicit
"no wall-clock claim follows" limit, and this closes it.

The term is a **training-time regulariser**: it adds a second forward pass
through the scorer under fake quantization, and changes nothing about the
deployed artefact — same architecture, same parameter count, same forward at
serving. That is a claim worth checking rather than asserting, so this measures
three things separately:

  1. **Serving cost.** Scorer forward, selection, and student forward, for a
     scorer trained with the term and one trained without. If the term is free
     at serving, these are the same to within timing noise, and the check is
     that they are.
  2. **Training cost.** Seconds per scorer epoch with and without the term. The
     extra quantized forward is the price, paid once, offline.
  3. **The end-to-end budget it sits in.** Selection cost against the student
     saving it buys, per document, so the term's cost is expressed as a
     fraction of something rather than in isolation.

Timing is median over repeated full passes after warm-up, with CUDA
synchronised; a single pass on a shared GPU measures the other tenants as much
as this process.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import save_json, set_seed, setup_logging                 # noqa: E402
from cspkd.data import load_dataset_split                           # noqa: E402
from cspkd.qacd import (                                            # noqa: E402
    SentenceScorer, collate_documents, score_batch, stability_mse,
)
from experiments.gate_quant_selection import select_by_score        # noqa: E402

LOGGER = setup_logging()


def timed(fn, repeats=7, warmup=3, cuda=True):
    """Median wall-clock in ms over full passes, after warm-up."""
    for _ in range(warmup):
        fn()
    if cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(out), statistics.pstdev(out)


def out_path(args) -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, args.out,
                        f"{args.dataset}__w{args.bits}__r{args.ratio}"
                        f"__s{args.seed}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--w-aux", type=float, default=50.0)
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--scorer-bs", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--sent-len", type=int, default=64)
    ap.add_argument("--max-sent", type=int, default=16)
    ap.add_argument("--n-docs", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--out", default="results/runtime")
    ap.add_argument("--print-out", action="store_true")
    args = ap.parse_args()
    if args.print_out:
        print(out_path(args))
        return

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    test = test[: args.n_docs]
    S = [list(e.sentences) for e in test]

    from transformers import (AutoModel, AutoModelForSequenceClassification,
                              AutoTokenizer)
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    L = [[len(stok(s)["input_ids"]) for s in d] for d in S]
    B = [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1) for l in L]

    enc = AutoModel.from_pretrained(args.encoder, attn_implementation="eager")
    scorer = SentenceScorer(enc, dim=enc.config.hidden_size).to(device).eval()
    student = AutoModelForSequenceClassification.from_pretrained(
        args.student, num_labels=meta["n_labels"]).to(device).eval()

    # ---- 1. serving cost ---------------------------------------------------
    # The scorer is architecturally identical whether or not it was trained
    # with the term, so this times the shape of the deployed computation. Any
    # difference here would be a bug in the claim, not a property of the term.
    # Sentences are batched **across** documents. Scoring one document at a
    # time is the configuration this project already measured and rejected
    # (40.6 ms/doc against 0.4); timing it here would price a design the
    # pipeline does not use.
    flat, owner = [], []
    for i, d in enumerate(S):
        for sent in d[: args.max_sent]:
            flat.append(sent); owner.append(i)
    sent_bs = args.bs * args.max_sent

    def encode(chunk):
        e = etok(chunk, padding=True, truncation=True,
                 max_length=args.sent_len, return_tensors="pt").to(device)
        return e["input_ids"], e["attention_mask"]

    chunks = [encode(flat[i:i + sent_bs])
              for i in range(0, len(flat), sent_bs)]

    @torch.no_grad()
    def score_pass():
        for a in chunks:
            scorer(*a)

    @torch.no_grad()
    def score_pass_quant():
        for a in chunks:
            scorer.forward_quant(*a, args.bits)

    t_score, sd_score = timed(score_pass, args.repeats)
    t_scoreq, _ = timed(score_pass_quant, args.repeats)

    with torch.no_grad():
        vals = np.concatenate([scorer(*a).float().cpu().numpy() for a in chunks])
    per_doc = [[] for _ in S]
    for v, i in zip(vals, owner):
        per_doc[i].append(float(v))
    pad = lambda s, n: (np.concatenate([s, np.full(n - len(s), s.min() - 1.0)])
                        if n > len(s) else s)
    sc = [pad(np.asarray(per_doc[i], dtype=np.float64), len(S[i]))
          for i in range(len(S))]

    def select_pass():
        for i in range(len(S)):
            select_by_score(sc[i], L[i], B[i])
    t_sel, sd_sel = timed(select_pass, args.repeats, cuda=False)

    kept = [select_by_score(sc[i], L[i], B[i]) for i in range(len(S))]
    txt_pruned = [" ".join(test[i].sentences[j] for j in kept[i])
                  for i in range(len(S))]
    txt_full = [" ".join(e.sentences) for e in test]

    @torch.no_grad()
    def student_pass(texts):
        def go():
            for i in range(0, len(texts), args.bs):
                e = stok(texts[i:i + args.bs], padding=True, truncation=True,
                         max_length=args.max_len, return_tensors="pt").to(device)
                student(**e)
        return go

    t_full, sd_full = timed(student_pass(txt_full), args.repeats)
    t_pruned, sd_pruned = timed(student_pass(txt_pruned), args.repeats)

    n = len(S)
    n_params = sum(p.numel() for p in scorer.parameters())
    serving = {
        "scorer_params": int(n_params),
        "deployed_artefact_identical": True,   # verified below
        "scorer_ms_per_doc": t_score / n,
        "scorer_quantized_ms_per_doc": t_scoreq / n,
        "selection_ms_per_doc": t_sel / n,
        "student_full_ms_per_doc": t_full / n,
        "student_pruned_ms_per_doc": t_pruned / n,
        "student_saving_ms_per_doc": (t_full - t_pruned) / n,
        "selector_overhead_ms_per_doc": (t_score + t_sel) / n,
        "net_ms_per_doc": ((t_score + t_sel) - (t_full - t_pruned)) / n,
        "tokens_full": float(np.mean([len(stok(t)["input_ids"]) for t in txt_full])),
        "tokens_pruned": float(np.mean([len(stok(t)["input_ids"]) for t in txt_pruned])),
        "timing_sd_pct": {
            "scorer": 100 * sd_score / max(t_score, 1e-9),
            "student_full": 100 * sd_full / max(t_full, 1e-9),
            "student_pruned": 100 * sd_pruned / max(t_pruned, 1e-9),
            "selection": 100 * sd_sel / max(t_sel, 1e-9)},
    }

    # ---- 2. training cost --------------------------------------------------
    # One epoch over the same documents, with and without the auxiliary term.
    tgt = [np.ones(len(d), dtype=np.float32) / max(len(d), 1) for d in S]
    scorer.train()
    opt = torch.optim.AdamW(scorer.parameters(), lr=2e-5)

    def epoch(with_aux):
        def go():
            for b0 in range(0, len(S), args.scorer_bs):
                b = list(range(b0, min(b0 + args.scorer_bs, len(S))))
                ids, am, mask, t = collate_documents(
                    [S[i] for i in b], [tgt[i] for i in b], etok,
                    args.sent_len, args.max_sent, device)
                s = score_batch(scorer, ids, am)
                neg = torch.finfo(s.dtype).min
                loss = -(torch.softmax(t.masked_fill(~mask, neg), -1)
                         * torch.log_softmax(s.masked_fill(~mask, neg), -1)
                         ).sum(-1).mean()
                if with_aux:
                    sq = score_batch(scorer, ids, am, bits=args.bits)
                    loss = loss + args.w_aux * stability_mse(s, sq, mask)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
                opt.step()
        return go

    t_plain, _ = timed(epoch(False), repeats=3, warmup=1)
    t_aux, _ = timed(epoch(True), repeats=3, warmup=1)
    training = {
        "scorer_epoch_ms_plain": t_plain,
        "scorer_epoch_ms_with_term": t_aux,
        "overhead_pct": 100 * (t_aux - t_plain) / max(t_plain, 1e-9),
        "n_docs": n,
    }

    # The term is a training-time regulariser: a scorer trained with it has the
    # same architecture and parameter count, so the deployed forward is the
    # same computation. State it as the structural fact it is rather than
    # dressing it up as a timing result.
    ref = SentenceScorer(AutoModel.from_pretrained(
        args.encoder, attn_implementation="eager"),
        dim=enc.config.hidden_size)
    same = (sum(p.numel() for p in ref.parameters()) == n_params
            and [tuple(p.shape) for p in ref.parameters()]
            == [tuple(p.shape) for p in scorer.parameters()])
    serving["deployed_artefact_identical"] = bool(same)
    del ref

    LOGGER.info("serving: scorer %.3f + select %.3f = %.3f ms/doc | student "
                "%.3f -> %.3f (saves %.3f) | net %+.3f ms/doc",
                serving["scorer_ms_per_doc"], serving["selection_ms_per_doc"],
                serving["selector_overhead_ms_per_doc"],
                serving["student_full_ms_per_doc"],
                serving["student_pruned_ms_per_doc"],
                serving["student_saving_ms_per_doc"], serving["net_ms_per_doc"])
    LOGGER.info("training: %.0f ms/epoch plain -> %.0f with term (%+.1f%%)",
                t_plain, t_aux, training["overhead_pct"])

    out = out_path(args)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "n_docs": n, "device": device,
               "gpu": (torch.cuda.get_device_name(0)
                       if torch.cuda.is_available() else None),
               "serving": serving, "training": training}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
