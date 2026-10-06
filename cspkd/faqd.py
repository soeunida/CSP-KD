"""Fragility-Aware Quantization Distillation (FAQD).

The idea: estimate, *before* quantizing, how much quantization noise will move
each sentence's selection score; call a document fragile when that predicted
shift exceeds the score margin between the last kept and first dropped
sentence; and spend a margin-widening loss only on the fragile documents.

Two things this module is built to let the measurement disagree with:

**The premise may already be dead.** Gate 1 closed across 27 cells — quantized
selection keeps as little as 16% of the full-precision subset and accuracy does
not move — and the parallel session's stability training and margin-adaptive
budgets both failed to beat doing nothing. If a flipped subset costs nothing on
average, widening the margin that prevents the flip buys nothing either. The
one way out is that the cost is concentrated in the fragile documents and
averaged away over the rest, which is exactly what :func:`fragile_mask` makes
testable rather than assumed.

**Selectivity may be vacuous.** The efficiency claim is that intervention is
sparse. The existing quantization gate already measured the median relative
margin at 0.0038 against INT4 score noise of 0.1086 — two orders apart. If
essentially every document is fragile at the target bit-width, "intervene only
where it is risky" is intervening everywhere, and the sparsity contribution
disappears regardless of whether the loss works.

The sensitivity estimate is a genuine first-order prediction, not a
measurement dressed up as one. ``jvp_sensitivity`` pushes the quantization
displacement dW through forward-mode autodiff, so it computes grad_W f . dW
without ever evaluating the quantized network. ``measured_shift`` evaluates the
quantized network and is the ground truth the estimate is scored against; the
two must not be confused, because if the estimate were computed from the
quantized forward there would be nothing to validate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cspkd.qacd import quantizable_names


# ---------------------------------------------------------------------------
# 1. The quantization displacement
# ---------------------------------------------------------------------------

@torch.no_grad()
def quant_delta(model: nn.Module, bits: int, stochastic: bool = False,
                generator: Optional[torch.Generator] = None
                ) -> Dict[str, torch.Tensor]:
    """dW = Q_b(W) - W for every Linear weight.

    ``stochastic`` rounds up with probability equal to the fractional part
    instead of to nearest. Round-to-nearest gives one deterministic
    displacement; stochastic rounding gives a distribution, so sampling it
    several times yields a *variance* of the predicted shift rather than a
    single number — which is what "how much will this move" should mean.
    """
    out: Dict[str, torch.Tensor] = {}
    targets = set(quantizable_names(model))
    qmax = 2 ** (bits - 1) - 1
    for name, p in model.named_parameters():
        if name not in targets:
            continue
        W = p.detach()
        s = W.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        r = W / s
        if stochastic:
            fl = torch.floor(r)
            frac = r - fl
            # a generator is bound to a device; the caller cannot know which
            # device the weights live on, so draw on the weight's device and
            # only use the generator when it matches
            g = generator if (generator is not None
                              and generator.device == r.device) else None
            up = (torch.rand(r.shape, generator=g, device=r.device,
                             dtype=r.dtype) < frac).to(r.dtype)
            q = fl + up
        else:
            q = torch.round(r)
        out[name] = (torch.clamp(q, -qmax, qmax) * s - W)
    return out


# ---------------------------------------------------------------------------
# 2. Predicted vs measured score shift
# ---------------------------------------------------------------------------

def jvp_sensitivity(scorer: nn.Module, args: tuple,
                    delta: Dict[str, torch.Tensor]) -> torch.Tensor:
    """First-order predicted score shift: grad_W f . dW, in one forward pass.

    Forward-mode autodiff evaluates the directional derivative along ``delta``
    directly. The alternative — one reverse-mode backward per sentence — costs
    a pass per sentence and returns the same number.

    Nothing here evaluates the quantized network: that is the point. The
    estimate has to be computable before quantizing, or there is no prediction
    to validate against :func:`measured_shift`.
    """
    params = {n: p.detach() for n, p in scorer.named_parameters()}
    buffers = {n: b.detach() for n, b in scorer.named_buffers()}
    tangents = {n: delta.get(n, torch.zeros_like(p)).to(p.dtype)
                for n, p in params.items()}

    def f(pr):
        return torch.func.functional_call(scorer, {**pr, **buffers}, args)

    try:
        _, out = torch.func.jvp(f, (params,), (tangents,))
        return out.detach()
    except (NotImplementedError, RuntimeError):
        # Fused attention kernels have no forward-AD rule. A central difference
        # along the same direction is the same derivative to O(eps^2), and — as
        # with the JVP — it never evaluates the network at the full quantized
        # step, so it is still a prediction rather than a measurement.
        return directional_derivative(scorer, args, delta)


@torch.no_grad()
def directional_derivative(scorer: nn.Module, args: tuple,
                           delta: Dict[str, torch.Tensor], eps: float = 1e-3
                           ) -> torch.Tensor:
    """(f(W + eps.dW) - f(W - eps.dW)) / (2 eps) — the JVP without forward AD."""
    params = {n: p.detach() for n, p in scorer.named_parameters()}
    buffers = {n: b.detach() for n, b in scorer.named_buffers()}

    def at(scale):
        pr = {n: (p + scale * delta[n].to(p.dtype)) if n in delta else p
              for n, p in params.items()}
        return torch.func.functional_call(scorer, {**pr, **buffers}, args)

    return ((at(eps) - at(-eps)) / (2 * eps)).detach()


@torch.no_grad()
def measured_shift(base_scores: torch.Tensor, quant_scores: torch.Tensor
                   ) -> torch.Tensor:
    """Ground truth: what the score actually did once the weights were rounded."""
    return quant_scores - base_scores


# ---------------------------------------------------------------------------
# 3. Margin, fragility, and the loss
# ---------------------------------------------------------------------------

def budget_boundary(scores: np.ndarray, tokens: Sequence[int], budget: int
                    ) -> Tuple[List[int], Optional[int], Optional[int]]:
    """The kept set, plus the last kept and first dropped sentence.

    Those two indices are the only pair whose order can change what the
    classifier reads, so they are where a margin is defined.
    """
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    kept, used, last = [], 0, None
    for i in order:
        if kept and used + tokens[i] > budget:
            continue
        kept.append(i); used += tokens[i]; last = i
        if used >= budget:
            break
    rest = [i for i in order if i not in set(kept)]
    return sorted(kept) or [order[0]], last, (rest[0] if rest else None)


def boundary_margin(scores: np.ndarray, tokens: Sequence[int], budget: int
                    ) -> float:
    """m(D) = f(s_(k)) - f(s_(k+1)) at the budget boundary."""
    _, lo, hi = budget_boundary(scores, tokens, budget)
    if lo is None or hi is None:
        return float("inf")             # nothing to flip
    return float(scores[lo] - scores[hi])


def fragile_mask(margins: Sequence[float], sigmas: Sequence[float]
                 ) -> np.ndarray:
    """Fragile(D) = 1[ m(D) < sigma_b(D) ]."""
    return np.asarray(margins, float) < np.asarray(sigmas, float)


def margin_widening_loss(scores: torch.Tensor, lo_idx: Sequence[int],
                         hi_idx: Sequence[int], sigma: torch.Tensor,
                         fragile: torch.Tensor) -> torch.Tensor:
    """Push the boundary gap past this document's own predicted shift.

    The hinge target is sigma_b(D) — the estimated quantization sensitivity —
    rather than a tuned constant. That is the part of the proposal worth
    testing: whether a per-document, per-bit-width target computed from the
    model beats a fixed one (measured separately as the `fixed_sigma` arm).
    """
    if not fragile.any():
        return scores.sum() * 0.0
    b = torch.arange(scores.shape[0], device=scores.device)
    gap = scores[b, lo_idx] - scores[b, hi_idx]
    return (F.relu(sigma - gap) * fragile).sum() / fragile.sum().clamp_min(1)


@dataclass
class FAQDConfig:
    bits: int = 4
    lam_kd: float = 1.0
    lam_margin: float = 1.0
    selective: bool = True       # False -> intervene on every document
    sigma_mode: str = "estimated"  # or "fixed": the ablation for STEP 1's value
    fixed_sigma: float = 0.1
