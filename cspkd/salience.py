"""Per-sentence task evidence, for evidence-aware pruning.

Why this exists
---------------
CSP-KD ranks sentences by PageRank centrality inside a semantic community. That
scores a sentence by how *typical* it is of the document's semantic structure —
a summarisation criterion. Classification needs something different: the
sentence that decides the label may sit at the periphery of the similarity
graph, while a boilerplate sentence that repeats the document's dominant topic
sits squarely at its centre.

The reproduction measures the consequence: pruning by centrality alone costs
-1.69 points on Amazon and -4.01 on Newsgroups against the unpruned baseline.
Those are documents whose decisive evidence was thrown away.

What is measured
----------------
Each sentence is scored by how well it *alone* reproduces the document-level
teacher prediction. Two scores are provided:

``support``   the probability the sentence alone assigns to the document's
              teacher-predicted class. Directly answers "is the label evidence
              in here?".
``agreement`` negative Jensen-Shannon divergence between the sentence's own
              teacher distribution and the document's. Rewards sentences that
              reproduce the *whole* prediction, not just its argmax, which
              matters when the document distribution is genuinely uncertain.

Cost is one extra classifier pass over sentences that are already being encoded
for the graph, so the pruning pipeline gains no new model and no new pass over
the document.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-8


@torch.no_grad()
def sentence_logits(model, tok, sentences: Sequence[str], device: str,
                    bs: int = 64, max_len: int = 128) -> np.ndarray:
    """Classifier logits for each sentence in isolation. Returns (N, C)."""
    out = []
    for i in range(0, len(sentences), bs):
        enc = tok(list(sentences[i:i + bs]), padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        out.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 2), np.float32)


def _js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence, symmetric and bounded. p: (N,C), q: (C,)."""
    q = q.unsqueeze(0).expand_as(p)
    m = 0.5 * (p + q)
    def kl(a, b):
        return (a * ((a + EPS).log() - (b + EPS).log())).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def sentence_evidence(sent_logits: np.ndarray,
                      doc_probs: np.ndarray,
                      mode: str = "support",
                      multilabel: bool = False) -> np.ndarray:
    """Task-evidence score per sentence, normalised to [0, 1].

    Args:
        sent_logits: (N, C) teacher logits for each sentence alone (already
            fused across teachers, or from a single teacher).
        doc_probs: (C,) the document-level teacher distribution.
        mode: "support" or "agreement".
    Returns:
        (N,) scores; higher means the sentence carries more of the label signal.
    """
    z = torch.from_numpy(np.asarray(sent_logits)).float()
    if z.numel() == 0:
        return np.zeros((0,), np.float32)
    d = torch.from_numpy(np.asarray(doc_probs)).float()

    if multilabel:
        p = torch.sigmoid(z)                                  # (N, C)
        # support: mass on the labels the document is predicted to carry
        active = (d > 0.5).float()
        if active.sum() == 0:
            active = (d == d.max()).float()
        s = (p * active).sum(-1) / active.sum().clamp_min(1.0)
        if mode == "agreement":
            s = -(p - d.unsqueeze(0)).abs().mean(-1)
    else:
        p = F.softmax(z, dim=-1)                              # (N, C)
        if mode == "agreement":
            s = -_js_divergence(p, d)
        else:
            y = int(torch.argmax(d))
            s = p[:, y]

    s = s.numpy().astype(np.float32)
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-9:
        # every sentence is equally (un)informative: fall back to a flat score
        # so the combination reduces to pure centrality rather than to noise
        return np.ones_like(s, dtype=np.float32)
    return (s - lo) / (hi - lo)


def combine_scores(centrality: np.ndarray, evidence: Optional[np.ndarray],
                   weight: float) -> np.ndarray:
    """Blend coverage and evidence: (1-w)*centrality + w*evidence.

    Both terms are min-max normalised first, because PageRank mass and a
    probability live on different scales and an unnormalised sum would let
    whichever has the larger range silently dominate. ``weight=0`` recovers the
    paper's centrality-only rule exactly.
    """
    c = np.asarray(centrality, dtype=np.float32)
    lo, hi = float(c.min()), float(c.max())
    c = (c - lo) / (hi - lo) if hi - lo > 1e-9 else np.ones_like(c)
    if evidence is None or weight <= 0.0:
        return c
    e = np.asarray(evidence, dtype=np.float32)
    w = float(min(max(weight, 0.0), 1.0))
    return (1.0 - w) * c + w * e
