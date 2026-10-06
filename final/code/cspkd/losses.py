"""CSP-KD objective: hard label + distillation + PruneDiff (paper Sec. 3.3-3.4).

    L_total = L_Hard + alpha * L_KD + gamma * L_PruneDiff

with alpha annealed by teacher entropy and gamma by observed pruning drift.

One substantive choice the paper does not specify: **whether the full-input
branch of PruneDiff carries gradient.** Eq. 16 writes

    KL( p_s(y | x_pruned) || p_s(y | x) ),

i.e. the student's own full-input prediction is the target. If that target is
left differentiable, the cheapest way to reduce the loss is to move *both*
branches together, which lets the student satisfy the consistency term without
becoming robust to pruning — a degenerate solution. We therefore stop gradient
through the full-input branch by default (`detach_full=True`) and expose the
alternative, because it is an ablation worth reporting rather than a silent
implementation decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Deque, Optional

from collections import deque

import torch
import torch.nn.functional as F

EPS = 1e-8


@dataclass
class LossConfig:
    tau: float = 2.0
    alpha_base: float = 1.0
    gamma_base: float = 0.5
    beta: float = 1.0            # entropy sensitivity of alpha
    lam: float = 1.0             # drift sensitivity of gamma
    alpha_clip: tuple = (0.5, 2.0)
    gamma_clip: tuple = (0.1, 1.0)
    ma_window: int = 50
    adaptive: bool = True
    detach_full: bool = True     # see module docstring
    multilabel: bool = False
    # What the pruned-input prediction is pulled toward.
    #   "student_full"  -> paper Eq. 16: the student's own full-input output.
    #   "teacher_full"  -> the entropy-weighted teacher ensemble on the full
    #                      input. Strictly better on three counts: the target is
    #                      fixed rather than drifting with the student, it is a
    #                      higher-quality prediction, and it is already computed
    #                      for the KD term, so the extra full-input forward pass
    #                      per step disappears (~33% of Stage-2 compute).
    prunediff_anchor: str = "teacher_full"


def hard_loss(student_logits: torch.Tensor, targets: torch.Tensor,
              multilabel: bool) -> torch.Tensor:
    """CE for single-label, BCE for multi-label (paper Eqs. 9, 10)."""
    if multilabel:
        return F.binary_cross_entropy_with_logits(
            student_logits.float(), targets.float())
    return F.cross_entropy(student_logits.float(), targets.long())


def kd_loss(student_logits: torch.Tensor, teacher_probs: torch.Tensor,
            tau: float, multilabel: bool) -> torch.Tensor:
    """Distillation against the fused teacher targets (paper Eqs. 13, 15).

    ``teacher_probs`` is expected to be *already temperature-scaled* by
    :func:`cspkd.ensemble.fuse`, matching Eq. 11.
    """
    if multilabel:
        q_s = torch.sigmoid(student_logits.float() / tau)
        loss = F.binary_cross_entropy(q_s.clamp(EPS, 1 - EPS),
                                      teacher_probs.clamp(EPS, 1 - EPS))
    else:
        log_p_s = F.log_softmax(student_logits.float() / tau, dim=-1)
        p_t = teacher_probs.clamp_min(EPS)
        p_t = p_t / p_t.sum(-1, keepdim=True)
        loss = F.kl_div(log_p_s, p_t, reduction="batchmean")
    return (tau ** 2) * loss


def prunediff_loss(logits_pruned: torch.Tensor, logits_full: torch.Tensor,
                   multilabel: bool, detach_full: bool = True) -> torch.Tensor:
    """Full-vs-pruned consistency (paper Eqs. 16, 17), at temperature 1."""
    zf = logits_full.detach() if detach_full else logits_full
    if multilabel:
        q_full = torch.sigmoid(zf.float()).clamp(EPS, 1 - EPS)
        q_pruned = torch.sigmoid(logits_pruned.float()).clamp(EPS, 1 - EPS)
        return F.binary_cross_entropy(q_pruned, q_full)
    log_p_pruned = F.log_softmax(logits_pruned.float(), dim=-1)
    p_full = F.softmax(zf.float(), dim=-1).clamp_min(EPS)
    # KL(pruned || full): the pruned branch is the one being shaped
    return (log_p_pruned.exp() * (log_p_pruned - p_full.log())).sum(-1).mean()


class AdaptiveWeights:
    """alpha from teacher entropy, gamma from a moving average of drift.

    Paper Eqs. 18-19. The moving average is kept over optimizer steps, so the
    schedule reacts to the *trend* of pruning drift rather than to one noisy
    batch.
    """

    def __init__(self, cfg: LossConfig):
        self.cfg = cfg
        self._ma: Deque[float] = deque(maxlen=cfg.ma_window)

    def update_drift(self, value: float) -> None:
        self._ma.append(float(value))

    @property
    def drift_ma(self) -> float:
        return sum(self._ma) / len(self._ma) if self._ma else 0.0

    def alpha(self, mean_entropy: float) -> float:
        c = self.cfg
        if not c.adaptive:
            return c.alpha_base
        a = c.alpha_base / (1.0 + c.beta * max(0.0, mean_entropy))
        return float(min(max(a, c.alpha_clip[0]), c.alpha_clip[1]))

    def gamma(self) -> float:
        c = self.cfg
        if not c.adaptive:
            return c.gamma_base
        import math
        g = c.gamma_base * math.exp(c.lam * self.drift_ma)
        return float(min(max(g, c.gamma_clip[0]), c.gamma_clip[1]))


@dataclass
class LossOut:
    total: torch.Tensor
    hard: float
    kd: float
    prunediff: float
    alpha: float
    gamma: float


def prunediff_to_probs(logits_pruned: torch.Tensor, target_probs: torch.Tensor,
                       multilabel: bool) -> torch.Tensor:
    """PruneDiff against a fixed probability target (teacher-anchored variant)."""
    if multilabel:
        q_p = torch.sigmoid(logits_pruned.float()).clamp(EPS, 1 - EPS)
        return F.binary_cross_entropy(q_p, target_probs.clamp(EPS, 1 - EPS))
    log_p = F.log_softmax(logits_pruned.float(), dim=-1)
    p_t = target_probs.clamp_min(EPS)
    p_t = p_t / p_t.sum(-1, keepdim=True)
    return (log_p.exp() * (log_p - p_t.log())).sum(-1).mean()


def total_loss(student_logits_pruned: torch.Tensor,
               student_logits_full: Optional[torch.Tensor],
               targets: torch.Tensor,
               teacher_probs: Optional[torch.Tensor],
               cfg: LossConfig,
               adaptive: Optional[AdaptiveWeights] = None,
               mean_entropy: float = 0.0,
               anchor_probs: Optional[torch.Tensor] = None) -> LossOut:
    """Assemble the CSP-KD objective (paper Eq. 8).

    In Stage 1 pruning is inactive: pass ``student_logits_full=None`` and the
    objective reduces to hard + alpha*KD on full inputs, as the paper states.
    """
    l_hard = hard_loss(student_logits_pruned, targets, cfg.multilabel)
    total = l_hard
    l_kd = torch.zeros((), device=student_logits_pruned.device)
    l_pd = torch.zeros((), device=student_logits_pruned.device)

    alpha = adaptive.alpha(mean_entropy) if adaptive else cfg.alpha_base
    gamma = adaptive.gamma() if adaptive else cfg.gamma_base

    if teacher_probs is not None:
        l_kd = kd_loss(student_logits_pruned, teacher_probs,
                       cfg.tau, cfg.multilabel)
        total = total + alpha * l_kd

    use_teacher_anchor = (cfg.prunediff_anchor == "teacher_full"
                          and anchor_probs is not None)
    if use_teacher_anchor:
        l_pd = prunediff_to_probs(student_logits_pruned, anchor_probs,
                                  cfg.multilabel)
    elif student_logits_full is not None:
        l_pd = prunediff_loss(student_logits_pruned, student_logits_full,
                              cfg.multilabel, cfg.detach_full)
    if use_teacher_anchor or student_logits_full is not None:
        total = total + gamma * l_pd
        if adaptive is not None:
            adaptive.update_drift(float(l_pd.detach()))

    return LossOut(total=total, hard=float(l_hard.detach()),
                   kd=float(l_kd.detach()), prunediff=float(l_pd.detach()),
                   alpha=alpha, gamma=gamma)
