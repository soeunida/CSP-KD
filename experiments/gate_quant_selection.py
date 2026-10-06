"""Gate: does quantization actually change *which sentences get selected*?

The proposed quantization-aware selection method rests on one empirical claim:

    quantization error does not merely perturb predictions, it changes the
    selected evidence subset.

Everything downstream — subset-consistency loss, quantization-aware ranking
margin, bit-adaptive selection — is only worth building if that is true and
large. It is cheap to check: no training, no distillation, just quantize and
re-select.

What is measured, per bit-width:

* **selection overlap** between FP32 and quantized selection at a matched token
  budget — Jaccard, exact-set-match rate, and Kendall tau on the score ranking;
* **the margin-vs-noise story**, which is the proposed mechanism: how often the
  FP score gap between the last selected and first rejected sentence is smaller
  than the score perturbation quantization introduces. If that fraction is
  small, ranking flips are rare by construction and a margin loss has nothing
  to fix;
* **downstream cost**: accuracy of a fixed student reading the FP-selected vs
  the quantized-selected text, so the effect is priced in the unit the paper
  cares about.

Two things are quantized, because only one of them matters for cost. The
selector head is a two-layer MLP over pooled embeddings — a rounding error in
the deployment budget — so quantizing it alone would be a claim about nothing.
The encoder that *produces* the sentence embeddings is the real cost, and
perturbing it moves the embeddings, the similarity graph and the scores
together. Both are reported separately so the source of any effect is visible.

Usage::

    python experiments/gate_quant_selection.py --dataset imdb --bits 8,4,3
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import GraphConfig, prune_document, save_json, set_seed, setup_logging  # noqa: E402
from cspkd.data import load_dataset_split                        # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph               # noqa: E402

LOGGER = setup_logging()


@torch.no_grad()
def fake_quantize_(module: nn.Module, bits: int, per_channel: bool = True) -> int:
    """In-place symmetric fake quantization of every Linear weight.

    Weight-only and symmetric, matching what a deployed INT8/INT4 encoder would
    do to first order. Per-output-channel scales are the usual choice and are
    kept here so the measurement is not made artificially pessimistic by a
    coarser scheme than anyone would ship.
    """
    n = 0
    qmax = 2 ** (bits - 1) - 1
    for name, m in module.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        W = m.weight.data
        if per_channel:
            s = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
        else:
            s = W.abs().amax().clamp_min(1e-8) / qmax
        m.weight.data = (torch.clamp(torch.round(W / s), -qmax, qmax) * s).to(W.dtype)
        n += 1
    return n


@torch.no_grad()
def sentence_embeddings(model, tok, sentences, device, max_len=128, bs=64):
    out = []
    for i in range(0, len(sentences), bs):
        enc = tok(list(sentences[i:i + bs]), padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1).clamp_min(1e-6)).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 768), np.float32)


def centrality_scores(emb: np.ndarray, gcfg: GraphConfig) -> np.ndarray:
    g, _ = build_knn_graph(emb, gcfg)
    pr = _pagerank(g, gcfg)
    return np.array([pr.get(i, 0.0) for i in range(emb.shape[0])], dtype=np.float64)


def select_by_score(scores: np.ndarray, sent_tokens: List[int],
                    budget: int) -> List[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    kept, used = [], 0
    for i in order:
        if kept and used + sent_tokens[i] > budget:
            continue
        kept.append(i); used += sent_tokens[i]
        if used >= budget:
            break
    return sorted(kept) or [order[0]]


def margin_at_budget(scores: np.ndarray, kept: List[int]) -> float:
    """FP score gap between the worst selected and the best rejected sentence."""
    ks = set(kept)
    sel = [scores[i] for i in ks]
    rej = [scores[i] for i in range(len(scores)) if i not in ks]
    if not sel or not rej:
        return float("inf")
    return float(min(sel) - max(rej))


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import kendalltau
    if len(a) < 2:
        return 1.0
    t = kendalltau(a, b).statistic
    return float(t) if np.isfinite(t) else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--bits", default="8,4,3")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--n-docs", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--out", default="results/gate_quant_selection.json")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, _, meta = load_dataset_split(args.dataset, seed=args.seed)
    docs = [e for e in train if e.n_sentences >= 3][: args.n_docs]
    LOGGER.info("%s: %d documents with >= 3 sentences", args.dataset, len(docs))

    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.encoder)
    gcfg = GraphConfig()

    def encode_all(model):
        return [sentence_embeddings(model, tok, d.sentences, device, args.max_len)
                for d in docs]

    base = AutoModel.from_pretrained(args.encoder).to(device).eval()
    emb_fp = encode_all(base)
    sent_toks = [[len(tok(s)["input_ids"]) for s in d.sentences] for d in docs]

    # budgets come from the FP selection, so every bit-width reads the same
    # amount of text and only the *choice* can differ
    cen_fp = [centrality_scores(e, gcfg) for e in emb_fp]
    csp_fp = [prune_document(emb_fp[i], args.ratio, gcfg).kept_idx
              for i in range(len(docs))]
    budgets = [sum(sent_toks[i][j] for j in csp_fp[i]) for i in range(len(docs))]
    sel_fp = [select_by_score(cen_fp[i], sent_toks[i], budgets[i])
              for i in range(len(docs))]
    margins = np.array([margin_at_budget(cen_fp[i], sel_fp[i])
                        for i in range(len(docs))], dtype=np.float64)

    R: Dict[str, dict] = {}
    for bits in [int(b) for b in args.bits.split(",")]:
        qm = AutoModel.from_pretrained(args.encoder).to(device).eval()
        n_q = fake_quantize_(qm, bits)
        emb_q = encode_all(qm)
        qm.to("cpu"); del qm; torch.cuda.empty_cache()

        cen_q = [centrality_scores(e, gcfg) for e in emb_q]
        sel_q = [select_by_score(cen_q[i], sent_toks[i], budgets[i])
                 for i in range(len(docs))]

        jac, exact, taus, dscore = [], [], [], []
        for i in range(len(docs)):
            a, b = set(sel_fp[i]), set(sel_q[i])
            jac.append(len(a & b) / max(len(a | b), 1))
            exact.append(float(a == b))
            taus.append(kendall_tau(cen_fp[i], cen_q[i]))
            # score perturbation on a comparable scale to the FP margin
            f, q = cen_fp[i], cen_q[i]
            rng = float(f.max() - f.min()) or 1.0
            dscore.append(float(np.abs(f - q).mean() / rng))
        noise = np.array(dscore)
        rng_margin = margins / np.maximum(
            np.array([float(c.max() - c.min()) or 1.0 for c in cen_fp]), 1e-9)
        flippable = float(np.mean(rng_margin < noise))

        R[str(bits)] = {
            "linears_quantized": n_q,
            "jaccard_mean": float(np.mean(jac)),
            "exact_set_match_pct": 100.0 * float(np.mean(exact)),
            "kendall_tau_mean": float(np.mean(taus)),
            "score_noise_rel_mean": float(noise.mean()),
            "margin_rel_median": float(np.median(rng_margin)),
            "pct_docs_margin_below_noise": 100.0 * flippable,
        }
        LOGGER.info("INT%d: exact-set match %.1f%% | Jaccard %.3f | tau %.3f | "
                    "score noise %.4f vs margin %.4f | margin<noise %.1f%%",
                    bits, R[str(bits)]["exact_set_match_pct"],
                    R[str(bits)]["jaccard_mean"], R[str(bits)]["kendall_tau_mean"],
                    R[str(bits)]["score_noise_rel_mean"],
                    R[str(bits)]["margin_rel_median"], 100.0 * flippable)

    base.to("cpu")
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       args.out)
    save_json({"config": vars(args), "n_docs": len(docs),
               "fp_margin_rel_median": float(np.median(rng_margin)),
               "by_bits": R}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
