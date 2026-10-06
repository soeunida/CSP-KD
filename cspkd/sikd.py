"""Selection-Invariant Knowledge Distillation (SIKD).

Every method in this project so far has tried to make the student select the
*same* sentences — the reference subset, the teacher's ranking, the
full-precision subset. All of them failed, and the measurements say why: the
selected set is not determined. Quantization reshuffles it down to 16% overlap
and accuracy does not move; a configuration at 0.59 overlap with the reference
scored higher than the reference. There is no single right subset to hit.

SIKD drops the target. The student is not asked which sentences to keep; it is
asked to give the same answer whichever admissible subset it is handed:

    L = L_task + λ1 · D(p(y|S), p(y|D)) + λ2 · D(p(y|S_a), p(y|S_b))
                 └── already exists as PruneDiff ──┘   └── new ──┘

Only the second term is new. The first is the teacher-anchored PruneDiff loss
this repository already uses, and it constrains each subset toward the full
document independently. The second constrains two subsets *to each other*,
which is a different thing: it penalises the student for having a preferred
subset at all, and it needs no teacher, no labels, and no reference selection.

The honest risk, stated up front because it decides how to read the result: if
different subsets already agree, the new term has nothing to close. The
parallel session's Gate 1 found accuracy flat across wildly different subsets,
which is the motivation *and* the threat. What makes this testable anyway is
that there is a measured gap SIKD could close — pruning still costs 1.69-4.01
points against reading the whole document, and PruneDiff did not close it.

**The control that decides the claim.** Consistency training sees two subsets
per document, so it gets twice the views of the data. Any gain could be that
augmentation rather than the consistency term. The ``multiview`` arm supervises
both subsets with everything *except* the consistency term, which isolates it.
Without that arm a positive result would not be attributable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Sampling admissible subsets
# ---------------------------------------------------------------------------

def gumbel_topk_subset(scores: np.ndarray, tokens: Sequence[int], budget: int,
                       rng: np.random.Generator, temp: float = 1.0) -> List[int]:
    """Sample a subset at a matched token budget, biased toward high scores.

    Perturbing the scores with Gumbel noise and taking the budgeted top-k draws
    from the Plackett-Luce distribution over orderings, so the samples are
    *plausible* selections rather than uniform random ones. That matters: the
    claim is invariance across the subsets a real selector might produce, and
    training against uniformly random subsets would ask for invariance to
    text no deployed system would ever pass in.

    ``temp`` controls how far the samples spread. At 0 this is deterministic
    top-k, which collapses the two views onto each other and makes the
    consistency term identically zero.
    """
    s = np.asarray(scores, dtype=np.float64)
    if temp > 0:
        g = rng.gumbel(size=s.shape)
        rngspan = float(s.max() - s.min()) or 1.0
        s = s + temp * rngspan * g
    order = np.argsort(-s)
    kept, used = [], 0
    for i in order:
        if kept and used + tokens[i] > budget:
            continue
        kept.append(int(i)); used += tokens[i]
        if used >= budget:
            break
    return sorted(kept) or [int(order[0])]


def sample_views(scores, tokens, budget, rng, temp: float, n: int = 2,
                 max_tries: int = 6) -> List[List[int]]:
    """Draw ``n`` subsets, preferring distinct ones.

    Identical views make the consistency term vanish, so a few retries are
    spent looking for a different draw. Documents with only one admissible
    subset simply return duplicates — the loss is then zero for them, which is
    correct rather than something to force.
    """
    views: List[List[int]] = []
    for _ in range(n):
        for _try in range(max_tries):
            v = gumbel_topk_subset(scores, tokens, budget, rng, temp)
            if not views or v != views[-1] or _try == max_tries - 1:
                views.append(v)
                break
    return views


def subset_diversity(views: Sequence[Sequence[int]]) -> float:
    """Mean pairwise Jaccard *distance* between views — 0 means identical."""
    if len(views) < 2:
        return 0.0
    d, n = 0.0, 0
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            a, b = set(views[i]), set(views[j])
            d += 1.0 - len(a & b) / max(len(a | b), 1); n += 1
    return d / max(n, 1)


# ---------------------------------------------------------------------------
# 2. Losses
# ---------------------------------------------------------------------------

@dataclass
class SIKDConfig:
    lam_full: float = 1.0        # D(p(y|S), p(y|D)) — teacher-anchored PruneDiff
    lam_cons: float = 1.0        # D(p(y|S_a), p(y|S_b)) — the new term
    multilabel: bool = False
    tau: float = 1.0
    symmetric: bool = True
    detach_b: bool = False


def _probs(logits: torch.Tensor, ml: bool, tau: float = 1.0) -> torch.Tensor:
    return torch.sigmoid(logits / tau) if ml else F.softmax(logits / tau, -1)


def _kl(p: torch.Tensor, q: torch.Tensor, ml: bool) -> torch.Tensor:
    if ml:
        return (p * ((p + 1e-8).log() - (q + 1e-8).log())
                + (1 - p) * ((1 - p + 1e-8).log() - (1 - q + 1e-8).log())).sum(-1)
    return (p * ((p + 1e-8).log() - (q + 1e-8).log())).sum(-1)


def subset_consistency(logits_a: torch.Tensor, logits_b: torch.Tensor,
                       cfg: SIKDConfig) -> torch.Tensor:
    """Agreement between the student's predictions on two different subsets.

    Symmetric by default: neither view is the reference, because neither is the
    correct subset — that is the whole premise. Using a one-sided KL would
    quietly reintroduce a privileged selection.
    """
    pa = _probs(logits_a, cfg.multilabel, cfg.tau)
    pb = _probs(logits_b, cfg.multilabel, cfg.tau)
    if cfg.detach_b:
        pb = pb.detach()
    if not cfg.symmetric:
        return _kl(pb.detach(), pa, cfg.multilabel).mean()
    m = 0.5 * (pa + pb)
    return (0.5 * _kl(pa, m, cfg.multilabel)
            + 0.5 * _kl(pb, m, cfg.multilabel)).mean()


def full_to_subset(logits_subset: torch.Tensor, anchor_probs: torch.Tensor,
                   cfg: SIKDConfig) -> torch.Tensor:
    """D(p(y|S), p(y|D)) with the teacher's full-document output as the anchor.

    Anchoring on the teacher rather than the student's own full-input forward
    is the choice this repository already made: the student's own anchor drifts
    during training and costs an extra forward pass.
    """
    p = _probs(logits_subset, cfg.multilabel, cfg.tau)
    return _kl(anchor_probs, p, cfg.multilabel).mean()
