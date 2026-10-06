"""Can CSP-KD prune these datasets at all? — a feasibility audit.

Before reproducing any accuracy number it is worth checking whether the pruning
mechanism can physically act on each benchmark, because the selection rule puts
a hard floor on how much can be removed:

    n_j = max(1, ceil(r * |C_j|))      (paper Eq. 21)

Every community keeps at least one sentence, and the ceiling rounds up. So for
a document of N sentences the retained count is bounded below by the number of
communities, and for small N the rule keeps *everything*: at r = 0.7 a document
of 3 sentences in one community keeps ceil(2.1) = 3.

This script measures, per benchmark:
  * the real sentence-count distribution under the paper's own segmentation,
  * the fraction of documents the rule cannot touch at all,
  * the achievable token-level prune ratio using genuine sentence embeddings,
  * and compares that with the prune ratio the paper reports.

Usage::

    python experiments/audit_prunability.py --datasets ag_news,sst2,imdb
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import GraphConfig, prune_document, save_json          # noqa: E402
from cspkd.data import load_dataset_split                         # noqa: E402

# Prune ratios reported in the paper (Table 4), for datasets it covers.
PAPER_PRUNE_RATIO: Dict[str, float] = {
    "ag_news": 18.3, "dbpedia": 31.4, "amazon": 24.6, "newsgroups": 35.2,
    "sst2": 12.5, "mrpc": 15.7, "yahoo": 36.8, "imdb": 39.7,
    "snli": 9.4, "mnli": 10.6,
}
PAPER_AVG_LEN: Dict[str, int] = {
    "ag_news": 142, "dbpedia": 248, "amazon": 187, "newsgroups": 295,
    "sst2": 89, "mrpc": 124, "yahoo": 312, "imdb": 319, "snli": 78, "mnli": 82,
}


@torch.no_grad()
def sentence_embeddings(sentences: List[str], model, tok, device,
                        batch: int = 64) -> np.ndarray:
    """Mean-pooled encoder embeddings, the paper's sentence representation.

    A lightweight encoder is used deliberately: the paper states that at serving
    time pruning must run without the teachers, so feasibility has to be judged
    with the embeddings that would actually be available.
    """
    out = []
    for i in range(0, len(sentences), batch):
        chunk = sentences[i:i + batch]
        enc = tok(chunk, padding=True, truncation=True, max_length=128,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state                     # (B, T, d)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
        out.append(pooled.float().cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 768))


def audit(tag: str, ratio: float, seed: int, n_docs: int,
          model, tok, device, student_tok) -> dict:
    train, _, meta = load_dataset_split(tag, seed=seed)
    docs = train[:n_docs]

    n_sent = np.array([d.n_sentences for d in docs])
    tok_full, tok_pruned, retention, n_clusters = [], [], [], []

    for d in docs:
        full_tokens = len(student_tok(d.text)["input_ids"])
        tok_full.append(full_tokens)
        if d.n_sentences <= 1:
            tok_pruned.append(full_tokens)
            retention.append(1.0)
            n_clusters.append(1)
            continue
        emb = sentence_embeddings(d.sentences, model, tok, device)
        r = prune_document(emb, ratio, GraphConfig())
        kept_text = " ".join(d.sentences[i] for i in r.kept_idx)
        tok_pruned.append(len(student_tok(kept_text)["input_ids"]))
        retention.append(r.sentence_retention)
        n_clusters.append(r.n_clusters)

    tf, tp = np.array(tok_full, float), np.array(tok_pruned, float)
    prune_ratio = 100.0 * (1.0 - tp.sum() / max(tf.sum(), 1.0))
    untouchable = 100.0 * float(np.mean(np.array(retention) >= 0.999))

    return {
        "dataset": tag, "ratio_r": ratio, "n_docs": len(docs),
        "sent_mean": float(n_sent.mean()), "sent_median": float(np.median(n_sent)),
        "pct_docs_le1_sentence": 100.0 * float((n_sent <= 1).mean()),
        "pct_docs_unprunable": untouchable,
        "tokens_full_mean": float(tf.mean()), "tokens_pruned_mean": float(tp.mean()),
        "achievable_prune_ratio_pct": prune_ratio,
        "paper_prune_ratio_pct": PAPER_PRUNE_RATIO.get(tag),
        "paper_avg_len": PAPER_AVG_LEN.get(tag),
        "clusters_mean": float(np.mean(n_clusters)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ag_news,sst2,mrpc,imdb,newsgroups")
    ap.add_argument("--ratio", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-docs", type=int, default=300)
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student-tok", default="distilbert-base-uncased")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder).to(device).eval()
    student_tok = AutoTokenizer.from_pretrained(args.student_tok)

    rows = []
    print(f"# prunability audit | r={args.ratio} encoder={args.encoder} "
          f"n_docs={args.n_docs}", flush=True)
    hdr = (f"{'dataset':11s} {'sent':>11s} {'<=1sent':>8s} {'unprun':>7s} "
           f"{'tok_full':>8s} {'achiev%':>8s} {'paper%':>7s} {'paper_len':>9s}")
    print(hdr); print("-" * len(hdr))
    for tag in args.datasets.split(","):
        try:
            r = audit(tag.strip(), args.ratio, args.seed, args.n_docs,
                      model, tok, device, student_tok)
        except Exception as e:
            print(f"{tag:11s} ERROR {type(e).__name__}: {str(e)[:50]}")
            continue
        rows.append(r)
        print(f"{r['dataset']:11s} {r['sent_mean']:5.1f}/{r['sent_median']:<5.0f} "
              f"{r['pct_docs_le1_sentence']:7.1f}% {r['pct_docs_unprunable']:6.1f}% "
              f"{r['tokens_full_mean']:8.0f} {r['achievable_prune_ratio_pct']:7.1f}% "
              f"{str(r['paper_prune_ratio_pct']):>6s}% {str(r['paper_avg_len']):>9s}",
              flush=True)

    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", "prunability_audit.json")
    save_json({"config": vars(args), "rows": rows}, out)
    print(f"\n# wrote {out}")


if __name__ == "__main__":
    main()
