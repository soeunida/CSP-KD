"""Entropy-weighted multi-teacher fusion (paper Sec. 3.2).

Teacher reliability is proxied by predictive entropy and turned into inverse-
entropy weights

    w_m = (1/(H_m + eps)) / sum_j (1/(H_j + eps)),

which are then used for *both* the soft target distribution and the sentence
embeddings that drive pruning, so condensation and distillation share one
notion of reliability.

Implementation notes a reproduction has to settle:

* **Weights are per-example, not per-batch.** Eq. 2 is written for a single
  input x, so H_m is computed per example and the weights differ across the
  batch. Averaging entropy over a batch first would silently change the method.
* **Entropy is measured at temperature 1**, not at the distillation temperature.
  Using the softened distribution would make every teacher look uncertain as
  tau grows and would flatten the weights toward uniform, which defeats the
  purpose. The paper does not say which; we take the unsoftened one and expose
  the alternative for the ablation.
* **The ensemble is a mixture of teacher distributions**, not a softmax over
  averaged logits (paper Eq. 6 sums softmax outputs). These differ whenever the
  teachers disagree, which is exactly the regime the method targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

EPS = 1e-8


@dataclass
class EnsembleOut:
    weights: torch.Tensor        # (B, M) per-example teacher weights
    probs: torch.Tensor          # (B, C) fused soft targets at temperature tau
    entropy: torch.Tensor        # (B, M) per-teacher entropy (nats)
    disagreement: torch.Tensor   # (B,)   mean pairwise KL between teachers


def _entropy_single(logits: torch.Tensor) -> torch.Tensor:
    """Predictive entropy of softmax(logits), in nats. logits: (..., C)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(-1)


def _entropy_multi(logits: torch.Tensor) -> torch.Tensor:
    """Label-wise binary entropy, averaged over labels (paper's multi-label rule)."""
    p = torch.sigmoid(logits.float()).clamp(EPS, 1 - EPS)
    h = -(p * p.log() + (1 - p) * (1 - p).log())
    return h.mean(-1)


def entropy_weights(teacher_logits: torch.Tensor,
                    multilabel: bool = False,
                    eps: float = 1e-6) -> tuple:
    """Inverse-entropy teacher weights (paper Eq. 2).

    Args:
        teacher_logits: (B, M, C) unsoftened logits.
    Returns:
        weights (B, M), entropy (B, M).
    """
    h = (_entropy_multi(teacher_logits) if multilabel
         else _entropy_single(teacher_logits))            # (B, M)
    inv = 1.0 / (h + eps)
    w = inv / inv.sum(dim=1, keepdim=True).clamp_min(EPS)
    return w, h


def teacher_disagreement(teacher_logits: torch.Tensor,
                         multilabel: bool = False) -> torch.Tensor:
    """Mean pairwise KL between teachers (paper Eq. 7). Returns (B,)."""
    B, M, _ = teacher_logits.shape
    if M < 2:
        return torch.zeros(B, device=teacher_logits.device)
    total = torch.zeros(B, device=teacher_logits.device, dtype=torch.float32)
    n_pairs = 0
    for i in range(M):
        for j in range(i + 1, M):
            zi, zj = teacher_logits[:, i].float(), teacher_logits[:, j].float()
            if multilabel:
                pi = torch.sigmoid(zi).clamp(EPS, 1 - EPS)
                pj = torch.sigmoid(zj).clamp(EPS, 1 - EPS)
                kl = (pi * (pi / pj).log() +
                      (1 - pi) * ((1 - pi) / (1 - pj)).log()).mean(-1)
            else:
                lpi, lpj = F.log_softmax(zi, -1), F.log_softmax(zj, -1)
                kl = (lpi.exp() * (lpi - lpj)).sum(-1)
            total += kl
            n_pairs += 1
    return total / max(n_pairs, 1)


def fuse(teacher_logits: torch.Tensor,
         tau: float = 2.0,
         multilabel: bool = False,
         weights: Optional[torch.Tensor] = None) -> EnsembleOut:
    """Entropy-weighted fusion of teacher predictions (paper Eqs. 2, 5, 6).

    The mixture is taken over *temperature-scaled teacher distributions*, which
    is what Eq. 6 specifies; note this is not the same as softmaxing a weighted
    average of logits.
    """
    w, h = entropy_weights(teacher_logits, multilabel) if weights is None \
        else (weights, (_entropy_multi if multilabel else _entropy_single)(teacher_logits))
    z = teacher_logits.float() / tau
    p_m = torch.sigmoid(z) if multilabel else F.softmax(z, dim=-1)   # (B, M, C)
    probs = (w.unsqueeze(-1) * p_m).sum(dim=1)                       # (B, C)
    td = teacher_disagreement(teacher_logits, multilabel)
    return EnsembleOut(weights=w, probs=probs, entropy=h, disagreement=td)


def fuse_embeddings(sent_emb: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted fusion of per-teacher sentence embeddings (paper Eq. 4).

    Args:
        sent_emb: (M, N, d) embeddings of N sentences from M teachers.
        weights:  (M,) reliability weights for this document.
    Returns:
        (N, d) ensemble sentence embeddings.
    """
    w = weights.to(sent_emb.dtype).view(-1, 1, 1)
    return (w * sent_emb).sum(dim=0)


def renormalize_encoder_only(weights: torch.Tensor,
                             is_encoder: torch.Tensor) -> torch.Tensor:
    """Zero out decoder-only teachers and renormalize (paper Sec. 4.1.6).

    Decoder-only teachers contribute prompt-derived class scores but no usable
    sentence embeddings, so pruning must be driven by encoder teachers alone.
    """
    m = weights * is_encoder.to(weights.dtype)
    s = m.sum(dim=-1, keepdim=True)
    # if no encoder teacher is present the caller has no embeddings at all;
    # fall back to uniform so the failure is visible rather than silent NaNs
    return torch.where(s > EPS, m / s.clamp_min(EPS),
                       torch.full_like(m, 1.0 / m.shape[-1]))
