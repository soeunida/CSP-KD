"""Distil teacher sentence-evidence into a serving-time scorer.

The problem this solves
-----------------------
Evidence-aware pruning needs to know which sentence carries the label. The
teachers can tell us that (:mod:`cspkd.salience`), but only at training time —
the deployment story in the draft is explicit that teachers are gone at serving,
and that pruning runs off a lightweight encoder. Scoring each sentence with a
classifier at serving would reintroduce a per-sentence forward pass, which eats
the latency the pruning was supposed to buy.

So the teacher's evidence judgement is distilled *once, offline* into a linear
head over the same lightweight sentence embeddings the graph is already built
from. At serving, scoring a sentence is one dot product against a cached vector
— free next to the encoding that has to happen anyway.

This keeps three properties the draft cares about:

* pruning at serving needs no teacher and no extra network,
* the extra serving cost is a matrix-vector product per sentence,
* and the selection rule can now prefer *evidence* over *typicality*, which is
  what the reproduction showed centrality was getting wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class EvidenceHead:
    """Ridge regression from a sentence embedding to its teacher evidence score."""

    w: np.ndarray            # (d,)
    b: float
    mu: np.ndarray           # (d,) feature mean used at fit time
    sigma: np.ndarray        # (d,) feature scale
    r2: float = 0.0          # in-sample fit quality, reported not trusted

    def score(self, emb: np.ndarray) -> np.ndarray:
        """Predicted evidence for each sentence, min-max normalised to [0, 1]."""
        x = (np.asarray(emb, dtype=np.float64) - self.mu) / self.sigma
        s = x @ self.w + self.b
        lo, hi = float(s.min()), float(s.max())
        if hi - lo < 1e-9:
            return np.ones_like(s, dtype=np.float32)
        return ((s - lo) / (hi - lo)).astype(np.float32)


def fit_evidence_head(embeddings: Sequence[np.ndarray],
                      evidence: Sequence[np.ndarray],
                      ridge: float = 1.0) -> EvidenceHead:
    """Fit the head on (sentence embedding, teacher evidence) pairs.

    Args:
        embeddings: per-document (N_i, d) lightweight sentence embeddings.
        evidence:   per-document (N_i,) teacher evidence scores in [0, 1].

    Fitting is a closed-form ridge solve on standardised features: the target is
    a bounded score, the feature count is a few hundred, and the point is a
    cheap monotone ranking signal rather than a calibrated regressor. Anything
    heavier would cost more offline than it saves online.
    """
    X = np.concatenate([np.asarray(e, dtype=np.float64) for e in embeddings
                        if len(e)], axis=0)
    y = np.concatenate([np.asarray(v, dtype=np.float64) for v in evidence
                        if len(v)], axis=0)
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"embedding/evidence length mismatch: {X.shape[0]} vs {y.shape[0]}")

    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma < 1e-6] = 1.0
    Xs = (X - mu) / sigma
    yc = y - y.mean()

    d = Xs.shape[1]
    A = Xs.T @ Xs + ridge * np.eye(d)
    w = np.linalg.solve(A, Xs.T @ yc)
    b = float(y.mean())

    pred = Xs @ w + b
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return EvidenceHead(w=w, b=b, mu=mu, sigma=sigma, r2=r2)


def evidence_order(emb: np.ndarray, head: Optional[EvidenceHead] = None,
                   scores: Optional[np.ndarray] = None) -> List[int]:
    """Priority order over sentences, most informative first.

    Accepts either a fitted head (deployment path) or precomputed teacher scores
    (oracle path, for measuring how much the distillation step costs).
    """
    if scores is None:
        if head is None:
            raise ValueError("need either a fitted head or precomputed scores")
        scores = head.score(emb)
    s = np.asarray(scores, dtype=np.float64)
    return sorted(range(len(s)), key=lambda i: (-s[i], i))


# ---------------------------------------------------------------------------
# Ranked evidence head
# ---------------------------------------------------------------------------
# The ridge head above regresses the evidence *value*, but selection only ever
# uses the induced *order*. Fitting values spends capacity on calibration that
# the downstream task discards, and the measured cost is large: the linear head
# recovers only ~1 of the 2-4 points that the teacher-evidence ceiling offers.
#
# Two changes follow from that diagnosis:
#   * train a pairwise ranking objective within each document, which is exactly
#     the quantity selection consumes;
#   * give the scorer the cheap structural features the linear head could not
#     see — position, length, graph centrality. These are free at serving (the
#     graph is built anyway) and position in particular is known to matter: the
#     "lead" baseline is statistically indistinguishable from CSP, so sentence
#     order carries real signal that an embedding-only scorer throws away.

@dataclass
class RankEvidenceHead:
    """Small MLP over [embedding, position, length, centrality], rank-trained."""

    state: dict
    mu: np.ndarray
    sigma: np.ndarray
    n_extra: int = 3
    val_rho: float = 0.0

    def _features(self, emb, pos=None, length=None, centrality=None):
        n, d = emb.shape
        pos = np.linspace(0, 1, n) if pos is None else np.asarray(pos, float)
        length = np.ones(n) if length is None else np.asarray(length, float)
        cen = np.ones(n) if centrality is None else np.asarray(centrality, float)
        def nz(v):
            lo, hi = float(v.min()), float(v.max())
            return (v - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(v)
        extra = np.stack([pos, nz(length), nz(cen)], axis=1)
        return np.concatenate([emb, extra], axis=1)

    def _module(self, d_in: int):
        # Built once and cached. score() is called per document, so rebuilding
        # the module and reloading its state dict each time cost more than the
        # forward pass itself (12k rebuilds in one experiment).
        m = getattr(self, "_cached", None)
        if m is None:
            m = _build_mlp(d_in, self.state)
            object.__setattr__(self, "_cached", m)
        return m

    def score(self, emb, pos=None, length=None, centrality=None) -> np.ndarray:
        import torch
        x = self._features(np.asarray(emb, float), pos, length, centrality)
        x = (x - self.mu) / self.sigma
        with torch.no_grad():
            m = self._module(x.shape[1])
            s = m(torch.from_numpy(x).float()).squeeze(-1).numpy()
        lo, hi = float(s.min()), float(s.max())
        if hi - lo < 1e-9:
            return np.ones_like(s, dtype=np.float32)
        return ((s - lo) / (hi - lo)).astype(np.float32)


def _build_mlp(d_in: int, state=None, hidden: int = 64):
    import torch.nn as nn
    if state is not None:
        # the width has to come from the weights, not from this default —
        # scoring rebuilt the module at a fixed 64 and silently worked only
        # because every head so far happened to be trained at 64
        w = state.get("0.weight")
        if w is not None:
            hidden = int(w.shape[0])
    m = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    if state is not None:
        m.load_state_dict(state)
    m.eval()
    return m


def fit_rank_head(embeddings, evidence, extras=None, hidden: int = 64,
                  epochs: int = 30, lr: float = 1e-3, val_frac: float = 0.2,
                  seed: int = 0) -> RankEvidenceHead:
    """Fit the scorer with a within-document pairwise ranking loss.

    ``extras`` is an optional per-document (pos, length, centrality) tuple list.
    Validation is a held-out *document* split scored by Spearman correlation
    against teacher evidence — the ranking quality that selection actually uses,
    rather than a regression R^2 that would not predict it.
    """
    import torch
    import torch.nn as nn
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    docs = []
    proto = RankEvidenceHead(state={}, mu=np.zeros(1), sigma=np.ones(1))
    for i, (e, y) in enumerate(zip(embeddings, evidence)):
        e = np.asarray(e, float)
        if e.shape[0] < 2:
            continue
        ex = extras[i] if extras is not None else (None, None, None)
        docs.append((proto._features(e, *ex), np.asarray(y, float)))
    if not docs:
        raise ValueError("no documents with >= 2 sentences")

    X = np.concatenate([d[0] for d in docs], axis=0)
    mu, sigma = X.mean(0), X.std(0)
    sigma[sigma < 1e-6] = 1.0

    idx = rng.permutation(len(docs))
    n_val = max(1, int(val_frac * len(docs)))
    val_ids, fit_ids = set(idx[:n_val].tolist()), idx[n_val:].tolist()

    model = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(),
                          nn.Linear(hidden, 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        rng.shuffle(fit_ids)
        model.train()
        for j in fit_ids:
            f, y = docs[j]
            xt = torch.from_numpy((f - mu) / sigma).float()
            yt = torch.from_numpy(y).float()
            s = model(xt).squeeze(-1)
            # all ordered pairs inside this document
            diff_s = s.unsqueeze(1) - s.unsqueeze(0)
            diff_y = yt.unsqueeze(1) - yt.unsqueeze(0)
            mask = diff_y.abs() > 1e-6
            if not bool(mask.any()):
                continue
            target = (diff_y[mask] > 0).float()
            loss = nn.functional.binary_cross_entropy_with_logits(
                diff_s[mask], target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    rhos = []
    with torch.no_grad():
        for j in val_ids:
            f, y = docs[j]
            s = model(torch.from_numpy((f - mu) / sigma).float()).squeeze(-1).numpy()
            if len(set(y.tolist())) > 1:
                r = spearmanr(s, y).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
    return RankEvidenceHead(state={k: v.clone() for k, v in model.state_dict().items()},
                            mu=mu, sigma=sigma,
                            val_rho=float(np.mean(rhos)) if rhos else 0.0)


# ---------------------------------------------------------------------------
# Budget-aware boundary ranking
# ---------------------------------------------------------------------------

def budgeted_selection(scores, tokens, budget) -> set:
    """The set a budgeted top-k selector would keep — the decision itself."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    kept, used = [], 0
    for i in order:
        if kept and used + tokens[i] > budget:
            continue
        kept.append(i); used += tokens[i]
        if used >= budget:
            break
    return set(kept or [order[0]])


def fit_boundary_head(embeddings, evidence, tokens, budgets, extras=None,
                      hidden: int = 64, epochs: int = 30, lr: float = 1e-3,
                      val_frac: float = 0.2, seed: int = 0, batch: int = 16,
                      global_weight: float = 0.1) -> RankEvidenceHead:
    """Fit the scorer on the pairs the *decision* actually depends on.

    ``fit_rank_head`` weights every ordered pair inside a document equally, but
    selection only consumes a budgeted top-k. Whether the head ranks the two
    best sentences in the right order changes nothing when both are kept; what
    changes the input to the classifier is the order of a pair that straddles
    the budget boundary. Most of the generic pairwise loss is therefore spent
    on comparisons that cannot affect the output, which is one candidate
    explanation for why the distilled head gives back 2.55 of the 4.82 points
    that teacher evidence buys.

    Here the teacher's own budgeted selection defines the boundary, and pairs
    that cross it carry the loss. A small ``global_weight`` on the remaining
    pairs keeps the ordering from degenerating away from the boundary, where
    it still has to be sane for other budgets.

    Documents are accumulated into minibatches before stepping — the per-
    document loop this replaces spends its time in Python rather than
    arithmetic.
    """
    import torch
    import torch.nn as nn
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    proto = RankEvidenceHead(state={}, mu=np.zeros(1), sigma=np.ones(1))
    docs = []
    for i, (e, y) in enumerate(zip(embeddings, evidence)):
        e = np.asarray(e, float)
        if e.shape[0] < 2:
            continue
        ex = extras[i] if extras is not None else (None, None, None)
        y = np.asarray(y, float)
        keep = budgeted_selection(y, tokens[i], budgets[i])
        docs.append((proto._features(e, *ex), y,
                     np.array([j in keep for j in range(e.shape[0])]),
                     list(tokens[i]), int(budgets[i])))
    if not docs:
        raise ValueError("no documents with >= 2 sentences")

    X = np.concatenate([d[0] for d in docs], axis=0)
    mu, sigma = X.mean(0), X.std(0)
    sigma[sigma < 1e-6] = 1.0

    idx = rng.permutation(len(docs))
    n_val = max(1, int(val_frac * len(docs)))
    val_ids, fit_ids = idx[:n_val].tolist(), idx[n_val:].tolist()

    model = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(),
                          nn.Linear(hidden, 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.functional.binary_cross_entropy_with_logits

    def doc_loss(j):
        f, y, keep, _tok, _bud = docs[j]
        xt = torch.from_numpy((f - mu) / sigma).float()
        yt = torch.from_numpy(y).float()
        kt = torch.from_numpy(keep)
        s = model(xt).squeeze(-1)
        d_s = s.unsqueeze(1) - s.unsqueeze(0)
        d_y = yt.unsqueeze(1) - yt.unsqueeze(0)
        valid = d_y.abs() > 1e-6
        if not bool(valid.any()):
            return None
        target = (d_y > 0).float()
        # pairs that straddle the teacher's budgeted selection
        cross = (kt.unsqueeze(1) & ~kt.unsqueeze(0)) | (~kt.unsqueeze(1) & kt.unsqueeze(0))
        loss = torch.zeros((), dtype=torch.float32)
        m = valid & cross
        if bool(m.any()):
            loss = loss + bce(d_s[m], target[m])
        m2 = valid & ~cross
        if global_weight and bool(m2.any()):
            loss = loss + global_weight * bce(d_s[m2], target[m2])
        return loss

    for _ in range(epochs):
        rng.shuffle(fit_ids)
        model.train()
        for b0 in range(0, len(fit_ids), batch):
            losses = [l for l in (doc_loss(j) for j in fit_ids[b0:b0 + batch])
                      if l is not None]
            if not losses:
                continue
            opt.zero_grad(set_to_none=True)
            (sum(losses) / len(losses)).backward()
            opt.step()

    model.eval()
    # validated the same way as fit_rank_head, plus the metric this head is
    # actually optimising: does it reproduce the teacher's chosen set?
    rhos, jac = [], []
    with torch.no_grad():
        for j in val_ids:
            f, y, keep, tok, bud = docs[j]
            s = model(torch.from_numpy((f - mu) / sigma).float()).squeeze(-1).numpy()
            if len(y) > 1 and np.std(y) > 1e-9 and np.std(s) > 1e-9:
                r = spearmanr(s, y).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
            # the metric this head optimises: at the document's own budget,
            # does it keep the sentences the teacher kept?
            pred = budgeted_selection(s, tok, bud)
            truth = set(np.flatnonzero(keep).tolist())
            jac.append(len(pred & truth) / max(len(pred | truth), 1))
    h = RankEvidenceHead(state={k: v.clone() for k, v in model.state_dict().items()},
                         mu=mu, sigma=sigma,
                         val_rho=float(np.mean(rhos)) if rhos else 0.0)
    object.__setattr__(h, "val_set_jaccard", float(np.mean(jac)) if jac else 0.0)
    return h


def transform_target(evidence, tokens=None, budgets=None, kind: str = "score",
                     shrink: float = 0.5):
    """Reshape the distillation target before any head is fitted.

    V2 measured an inversion: the head that reproduced teacher evidence *more*
    faithfully (rank MLP, rho 0.375-0.511) classified *worse* downstream than
    the head that reproduced it less faithfully (ridge). Fitting the target
    better making the product worse is the signature of a noisy target, not of
    a weak head — the evidence score is itself only a moderate proxy for
    measured sentence importance, so capacity spent matching it exactly is
    capacity spent memorising its per-document noise.

    Changing the target is therefore the intervention the measurement points
    at, and it is orthogonal to the head: any of these can be fitted by ridge,
    rank or boundary.

    ``score``   the raw evidence, i.e. what every head has used so far.
    ``rank``    within-document normalised rank. Discards magnitude and keeps
                only the order, which is all a top-k selector consumes.
    ``shrunk``  pulled toward the document mean by ``shrink``. A continuous
                capacity dial on the *target* rather than on the model.
    ``binary``  1 for the sentences the teacher's own budgeted selection keeps,
                0 otherwise — the teacher's decision instead of its scores, and
                the lowest-variance form of the same supervision.
    """
    out = []
    for i, y in enumerate(evidence):
        y = np.asarray(y, float)
        n = y.shape[0]
        if kind == "score" or n < 2:
            out.append(y); continue
        if kind == "rank":
            order = np.argsort(np.argsort(y))
            out.append(order / max(n - 1, 1))
        elif kind == "shrunk":
            out.append((1.0 - shrink) * y + shrink * float(y.mean()))
        elif kind == "binary":
            if tokens is None or budgets is None:
                raise ValueError("binary target needs tokens and budgets")
            keep = budgeted_selection(y, tokens[i], budgets[i])
            out.append(np.array([1.0 if j in keep else 0.0 for j in range(n)]))
        else:
            raise ValueError(f"unknown target kind: {kind}")
    return out
