"""E3 — At a matched token budget, does CSP select better sentences than trivial rules?

The draft compares CSP against random pruning and reports large wins. Two things
are missing from that comparison, and both favour the proposed method:

1. **A matched budget.** CSP's realised retention is set by the cluster structure
   (the max(1, .) floor means it often keeps more than `r`), so comparing it to a
   baseline run at nominal `r` compares different amounts of surviving text.
   Here every baseline is given *exactly* the per-document sentence count CSP
   chose, so the only difference is *which* sentences survive.

2. **A lead baseline.** "Keep the first n sentences" is the standard summarisation
   control and is notoriously hard to beat on news. The draft never runs it.

Also included: `longest` (a length prior) and `centrality_global` (PageRank on
the whole graph, no community structure) — the latter isolates how much the
*clustering* step contributes over plain centrality, which is the part of
Algorithm 1 the paper argues for.

Pruning is evaluated with KD switched off so this measures the selection rule
alone, not selection plus supervision.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cspkd.data import load_dataset_split  # noqa: E402
from cspkd.teachers import TextDS, collate, predict_logits, sentence_embeddings  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402

METHODS = ["csp", "random", "lead", "longest", "centrality_global", "none"]


def embed_documents(examples, encoder_id, device, max_len=128):
    """Sentence embeddings from an off-the-shelf encoder.

    Deliberately *not* the fine-tuned teachers: the draft's deployment story
    (Sec. 4.1) has pruning run from a lightweight encoder at serving time, and
    using task-fine-tuned teachers here would leak label information into the
    selection step.
    """
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(encoder_id)
    model = AutoModel.from_pretrained(encoder_id).to(device).eval()
    out = [sentence_embeddings(model, tok, e.sentences, device, max_len=max_len)
           if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
           for e in examples]
    del model
    torch.cuda.empty_cache()
    return out


def csp_select(emb, ratio, graph_cfg, min_sentences):
    from cspkd.graph import prune_document

    return prune_document(emb, ratio, graph_cfg, min_sentences=min_sentences).kept_idx


def baseline_order(method, emb, sentences, rng, graph_cfg):
    """Priority order over sentence indices for a non-CSP rule (best first)."""
    n = len(sentences)
    if method == "random":
        return rng.permutation(n).tolist()
    if method == "lead":
        return list(range(n))
    if method == "longest":
        return sorted(range(n), key=lambda i: (-len(sentences[i]), i))
    if method == "centrality_global":
        from cspkd.graph import _pagerank, build_knn_graph

        g, _ = build_knn_graph(emb, graph_cfg)
        pr = _pagerank(g, graph_cfg)
        return sorted(range(n), key=lambda i: (-pr.get(i, 0.0), i))
    raise ValueError(method)


def take_to_budget(order, sent_tokens, budget):
    """Fill up to `budget` subword tokens in priority order.

    Matching on *sentence count* is not a matched budget: CSP prefers central
    sentences, which are systematically longer, so at equal sentence count it
    was taking ~8 points more tokens than the baselines on IMDb — and would have
    been credited for accuracy bought with extra text. Budgeting in tokens is
    what makes the comparison about selection rather than about quantity.
    """
    if not order:             # 20 Newsgroups contains genuinely empty documents
        return []
    kept, used = [], 0
    for i in order:
        t = sent_tokens[i]
        if kept and used + t > budget:
            continue          # skip, not break: a shorter later sentence may fit
        kept.append(i)
        used += t
    return sorted(kept) or [order[0]]


def join(sentences, idx):
    """Re-emit the selected sentences in original document order.

    Falls back to the whole document when the selection is empty, so a degenerate
    document never becomes an empty training example (which would silently teach
    the classifier on a blank input).
    """
    return " ".join(sentences[i] for i in idx) if idx else " ".join(sentences)


def token_len(tok, texts, max_len):
    return float(np.mean([len(tok(t, truncation=True, max_length=max_len)["input_ids"])
                          for t in texts]))


def train_eval(student_id, tr_texts, tr_labels, te_texts, te_labels, n_labels,
               device, args):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from sklearn.metrics import accuracy_score, f1_score
    import torch.nn.functional as F

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(student_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        student_id, num_labels=n_labels).to(device)
    dl = DataLoader(TextDS(tr_texts, tr_labels, tok, args.max_len),
                    batch_size=args.bs, shuffle=True, collate_fn=collate(tok))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, 1.0, 0.1, total_iters=max(1, args.epochs * len(dl)))
    model.train()
    for ep in range(args.epochs):
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = F.cross_entropy(model(**batch).logits, batch["labels"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    lg = predict_logits(model, tok, te_texts, device, max_len=args.max_len)
    pred = lg.argmax(-1)
    y = np.asarray(te_labels)
    del model
    torch.cuda.empty_cache()
    return dict(accuracy=float(accuracy_score(y, pred) * 100),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0) * 100))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out-dir", default="results/parallel/e3_retention")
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
    from transformers import AutoTokenizer

    gcfg = GraphConfig(seed=args.seed)
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    stok = AutoTokenizer.from_pretrained(args.student)

    LOGGER.info("embedding %d train + %d test docs", len(train), len(test))
    emb_tr = embed_documents(train, args.encoder, device)
    emb_te = embed_documents(test, args.encoder, device)

    # CSP first: its per-document keep-count becomes the budget for every baseline.
    csp_tr = [csp_select(e, args.ratio, gcfg, 1) for e in emb_tr]
    csp_te = [csp_select(e, args.ratio, gcfg, 1) for e in emb_te]

    full_tr = [e.text for e in train]
    full_te = [e.text for e in test]
    tok_full = token_len(stok, full_te, args.max_len)

    # Per-sentence token lengths, so the baselines can be given CSP's *token*
    # budget document by document.
    def sent_tok_lens(examples):
        return [[len(stok(s, add_special_tokens=False)["input_ids"]) for s in e.sentences]
                for e in examples]

    slen_tr, slen_te = sent_tok_lens(train), sent_tok_lens(test)
    budget_tr = [sum(sl[i] for i in k) for sl, k in zip(slen_tr, csp_tr)]
    budget_te = [sum(sl[i] for i in k) for sl, k in zip(slen_te, csp_te)]

    rng = np.random.default_rng(args.seed)
    rows = {}
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        if method == "none":
            tr_txt, te_txt = full_tr, full_te
            kept_te = [list(range(e.n_sentences)) for e in test]
        elif method == "csp":
            tr_txt = [join(e.sentences, k) for e, k in zip(train, csp_tr)]
            te_txt = [join(e.sentences, k) for e, k in zip(test, csp_te)]
            kept_te = csp_te
        else:
            keep_tr = [take_to_budget(baseline_order(method, emb, e.sentences, rng, gcfg), sl, b)
                       for e, emb, sl, b in zip(train, emb_tr, slen_tr, budget_tr)]
            kept_te = [take_to_budget(baseline_order(method, emb, e.sentences, rng, gcfg), sl, b)
                       for e, emb, sl, b in zip(test, emb_te, slen_te, budget_te)]
            tr_txt = [join(e.sentences, k) for e, k in zip(train, keep_tr)]
            te_txt = [join(e.sentences, k) for e, k in zip(test, kept_te)]

        tok_pruned = token_len(stok, te_txt, args.max_len)
        scores = train_eval(args.student, tr_txt, [e.label for e in train],
                            te_txt, [e.label for e in test], meta["n_labels"],
                            device, args)
        rows[method] = dict(
            **scores,
            tokens_test=round(tok_pruned, 2),
            token_retention_pct=round(100 * tok_pruned / max(tok_full, 1e-9), 2),
            sentences_kept=round(float(np.mean([len(k) for k in kept_te])), 2),
        )
        LOGGER.info("  %-18s acc=%.2f  tok_ret=%.1f%%", method,
                    scores["accuracy"], rows[method]["token_retention_pct"])

    result = dict(
        dataset=args.dataset, ratio=args.ratio, seed=args.seed,
        student=args.student, encoder=args.encoder,
        n_train=len(train), n_test=len(test),
        avg_sentences_test=float(np.mean([e.n_sentences for e in test])),
        tokens_full_test=round(tok_full, 2),
        methods=rows,
        runtime_s=round(time.time() - t0, 1),
    )
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
