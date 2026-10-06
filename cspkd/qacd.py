"""Quantization-Aware Counterfactual Distillation (QACD).

The premise this module implements: distillation teaches a student *which
sentences matter*, and then quantization silently undoes it. Measured here
earlier, INT4 keeps only 49.2% of the FP32 selected subsets and INT3 only
24.0% — the selection is genuinely destroyed. So instead of supervising the
FP student and hoping the low-bit copy inherits the behaviour, the teacher
supervises the quantized student directly:

    teacher LOO importance ──┬──> student, FP weights
                             └──> student, fake-quantized weights
                        plus a ranking term tying the two orders together

Three design points that decide whether this works at all:

**Straight-through gradients.** ``round()`` has zero derivative almost
everywhere, so a fake-quantized forward with plain rounding trains nothing —
the quantized branch would contribute exactly no gradient and the method would
silently collapse to ordinary KD. :func:`ste_fake_quant` passes the gradient
through the rounding, which is what makes "supervise the quantized student"
mean anything.

**Functional re-application, not in-place mutation.** The quantized weights are
built as a *function of* the live parameters and applied through
``torch.func.functional_call``. Mutating ``m.weight.data`` in place — the way
the measurement-only gate does it — would detach the quantized branch from the
parameters and, again, train nothing.

**Rank targets, not value targets.** Matching INT4 scores to FP scores point by
point asks for the wrong invariant: scores are free to shrink under
quantization as long as the order survives, and forcing the values to agree
spends capacity fighting a harmless shift. The losses here are listwise and
pairwise over *orderings*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Differentiable fake quantization
# ---------------------------------------------------------------------------

def ste_fake_quant(W: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-output-channel fake quantization with a straight-through
    estimator.

    Forward is the same rounding the deployment-time quantizer would apply, so
    the loss sees genuinely quantized activations. Backward pretends the
    rounding was the identity, so gradients reach the underlying FP weights.
    The scale is computed from the detached weight: treating it as a function
    of ``W`` would let the model shrink its own quantization error by shrinking
    the weights, which is a degenerate way to satisfy the objective.
    """
    if bits >= 16:
        return W
    qmax = 2 ** (bits - 1) - 1
    s = W.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    Wq = torch.clamp(torch.round(W / s), -qmax, qmax) * s
    return W + (Wq - W).detach()          # value of Wq, gradient of W


def quantizable_names(model: nn.Module) -> List[str]:
    """Parameter names of every ``nn.Linear`` weight — the deployment cost.

    Embeddings, LayerNorm and biases are left alone: they are a small share of
    the parameters and quantizing them is not what an INT4 deployment of this
    encoder would do.
    """
    out = []
    for mod_name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            out.append(f"{mod_name}.weight" if mod_name else "weight")
    return out


class QuantView:
    """Runs a module with fake-quantized Linear weights, differentiably."""

    def __init__(self, model: nn.Module, bits: int):
        self.model = model
        self.bits = bits
        self.targets = set(quantizable_names(model))

    def __call__(self, *args, **kwargs):
        if self.bits >= 16:
            return self.model(*args, **kwargs)
        params = {n: (ste_fake_quant(p, self.bits) if n in self.targets else p)
                  for n, p in self.model.named_parameters()}
        params.update({n: b for n, b in self.model.named_buffers()})
        return torch.func.functional_call(self.model, params, args, kwargs)


# ---------------------------------------------------------------------------
# 2. The selection head
# ---------------------------------------------------------------------------

class SentenceScorer(nn.Module):
    """Encoder + MLP producing one importance score per sentence.

    Sentences are encoded independently and mean-pooled, matching how the
    selection actually runs at deployment: the scorer has to rank sentences
    before the document is assembled, so it cannot condition on the pruned
    context it is helping to build.
    """

    def __init__(self, encoder: nn.Module, hidden: int = 256, dim: int = 768):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1))

    def embed(self, input_ids, attention_mask, encoder=None):
        enc = encoder if encoder is not None else self.encoder
        h = enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp_min(1e-6)

    def forward(self, input_ids, attention_mask, encoder=None):
        return self.head(self.embed(input_ids, attention_mask, encoder)).squeeze(-1)

    def forward_quant(self, input_ids, attention_mask, bits: int,
                      where: str = "both"):
        """Score with the encoder and/or the head fake-quantized.

        ``where`` isolates which stage the perturbation enters, so a shift in
        the selection can be attributed rather than just observed: "encoder"
        leaves the head in full precision and "head" leaves the encoder in full
        precision. "both" is the deployment setting and stays the default, so
        callers that do not ask for a location are unaffected.
        """
        if where not in ("head", "encoder", "both"):
            raise ValueError(f"where must be head/encoder/both, got {where!r}")
        enc = QuantView(self.encoder, bits) if where in ("encoder", "both") else None
        emb = self.embed(input_ids, attention_mask, encoder=enc)
        head = QuantView(self.head, bits) if where in ("head", "both") else self.head
        return head(emb).squeeze(-1)


# ---------------------------------------------------------------------------
# 3. Losses
# ---------------------------------------------------------------------------

@dataclass
class QACDConfig:
    bits: int = 4
    w_cf_fp: float = 1.0        # teacher -> FP student
    w_cf_q: float = 1.0         # teacher -> quantized student
    w_rank: float = 1.0         # FP order == quantized order
    w_stab: float = 0.0         # value-matching control (the approach that failed)
    tau: float = 1.0
    margin: float = 0.1


def listwise_kd(scores: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """KL between the student's and the teacher's importance distribution.

    Importance is only meaningful relative to the other sentences of the same
    document, so the supervision is a distribution over the document rather
    than a per-sentence regression: it constrains the order and the relative
    gaps while leaving the absolute scale free.
    """
    neg = torch.finfo(scores.dtype).min
    ls = F.log_softmax(scores.masked_fill(~mask, neg) / tau, dim=-1)
    pt = F.softmax(target.masked_fill(~mask, neg) / tau, dim=-1)
    return -(pt * ls).sum(-1).mean()


def pairwise_rank_preservation(fp: torch.Tensor, q: torch.Tensor,
                               mask: torch.Tensor,
                               margin: float = 0.1) -> torch.Tensor:
    """Penalise pairs whose order flips between FP and quantized scores.

    For every ordered pair the FP branch ranks ``i`` above ``j``, the quantized
    branch is asked to keep ``i`` above ``j`` by at least ``margin``. Pairs the
    FP branch itself considers near-ties contribute little, so the loss spends
    its budget on the decisions selection actually depends on. The FP order is
    detached: this term should teach the quantized branch to follow, not drag
    the FP branch toward whatever the quantized branch already does.
    """
    fp = fp.detach()
    pair = mask.unsqueeze(2) & mask.unsqueeze(1)
    d_fp = fp.unsqueeze(2) - fp.unsqueeze(1)        # [B, i, j]
    d_q = q.unsqueeze(2) - q.unsqueeze(1)
    keep = pair & (d_fp > 0)
    if not keep.any():
        return q.sum() * 0.0
    # weight by how confident the FP order is about the pair
    w = d_fp.abs().clamp_max(1.0)
    loss = F.relu(margin - d_q) * w
    return (loss * keep).sum() / keep.sum().clamp_min(1)


def stability_mse(fp: torch.Tensor, q: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
    """Control: force quantized scores to equal FP scores value-for-value."""
    d = (q - fp.detach()) ** 2
    return (d * mask).sum() / mask.sum().clamp_min(1)


def qacd_loss(fp: torch.Tensor, q: torch.Tensor, target: torch.Tensor,
              mask: torch.Tensor, cfg: QACDConfig
              ) -> Tuple[torch.Tensor, Dict[str, float]]:
    parts: Dict[str, float] = {}
    total = fp.sum() * 0.0
    if cfg.w_cf_fp:
        l = listwise_kd(fp, target, mask, cfg.tau)
        total = total + cfg.w_cf_fp * l; parts["cf_fp"] = float(l)
    if cfg.w_cf_q:
        l = listwise_kd(q, target, mask, cfg.tau)
        total = total + cfg.w_cf_q * l; parts["cf_q"] = float(l)
    if cfg.w_rank:
        l = pairwise_rank_preservation(fp, q, mask, cfg.margin)
        total = total + cfg.w_rank * l; parts["rank"] = float(l)
    if cfg.w_stab:
        l = stability_mse(fp, q, mask)
        total = total + cfg.w_stab * l; parts["stab"] = float(l)
    return total, parts


# ---------------------------------------------------------------------------
# 4. Batching
# ---------------------------------------------------------------------------

def collate_documents(docs: Sequence[Sequence[str]],
                      targets: Sequence[np.ndarray], tok, max_len: int,
                      max_sent: int, device: str):
    """Pack documents into a [B, S, L] batch with a sentence mask.

    Every sentence of a document must be scored in the same forward pass, since
    both the listwise target and the ranking term are defined across the
    document.
    """
    B = len(docs)
    S = min(max_sent, max(len(d) for d in docs))
    flat, mask = [], torch.zeros(B, S, dtype=torch.bool)
    tgt = torch.zeros(B, S)
    for i, d in enumerate(docs):
        n = min(len(d), S)
        mask[i, :n] = True
        tgt[i, :n] = torch.from_numpy(np.asarray(targets[i][:n], dtype=np.float32))
        flat += list(d[:n]) + [""] * (S - n)
    enc = tok(flat, padding="max_length", truncation=True, max_length=max_len,
              return_tensors="pt")
    return (enc["input_ids"].view(B, S, -1).to(device),
            enc["attention_mask"].view(B, S, -1).to(device),
            mask.to(device), tgt.to(device))


def score_batch(model: SentenceScorer, ids, am, bits: Optional[int] = None):
    B, S, L = ids.shape
    f = model.forward_quant if bits else model.forward
    s = f(ids.view(B * S, L), am.view(B * S, L), bits) if bits \
        else f(ids.view(B * S, L), am.view(B * S, L))
    return s.view(B, S)
