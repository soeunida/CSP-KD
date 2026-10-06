"""Set-level selection: distil the teacher's *subset*, not per-sentence scores.

Why the previous step was not enough
------------------------------------
`cspkd.salience` scores each sentence in isolation and `cspkd.evidence_head`
distils those scores. Both treat selection as a per-sentence ranking problem,
and that representation cannot express two things a good subset needs:

* **redundancy** — two near-duplicate sentences both score highly, so a top-k
  rule spends two slots on one piece of information;
* **complementarity** — two sentences that are individually unremarkable but
  jointly decisive never rank high enough to be picked together.

So the measured transfer gap (teacher-evidence minus learned, +2.1 to +3.8
points) may not be a capacity problem in the head at all. It may be that the
target itself — an independent score per sentence — has already thrown the
interaction away, in which case no amount of head capacity recovers it.

What this module does
---------------------
1. **A set-level oracle.** Instead of asking "how good is sentence i alone?",
   greedily build the subset that best reproduces the teacher's full-document
   prediction under the token budget. Adding a duplicate buys nothing, so
   redundancy is penalised automatically; a sentence that only helps in company
   is picked once its partner is in, so complementarity is representable.
   The greedy *order* is the supervision signal: at each step the chosen
   sentence is the one with the largest marginal gain.

2. **A marginal-gain student.** A small model scores ``g(i | S)`` — the utility
   of adding sentence i to the partial set S — from features that include the
   sentence's own content, its similarity to what is already selected, and how
   much budget remains. Trained with a step-wise cross-entropy against the
   oracle's choice among the remaining candidates.

3. **Greedy inference.** Selection at serving repeats the same argmax. No
   teacher, one small forward per step over the remaining candidates.

This is the submodular shape ``F(S) = Σ rel(i) − λ Σ red(i,j) + μ cov(S)``, but
with the relevance/redundancy trade-off learned from the teacher's own subset
choices rather than hand-weighted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8


# ---------------------------------------------------------------------------
# 1. Set-level oracle
# ---------------------------------------------------------------------------
def greedy_oracle_set(sentences: Sequence[str], sent_tokens: Sequence[int],
                      budget: int, score_subset: Callable[[List[List[int]]], np.ndarray],
                      emb: Optional[np.ndarray] = None,
                      pair_lookahead: bool = True,
                      tie_eps: float = 1e-6) -> List[int]:
    """Greedily build the subset that best reproduces the teacher's prediction.

    Args:
        score_subset: takes a list of candidate index-subsets and returns an
            agreement score per subset (higher = closer to the teacher's
            full-document prediction). Batched so one call covers a whole step.
        budget: token budget for the document.

    Returns:
        Selected indices **in greedy order** — the order is the supervision
        signal, so it is deliberately not sorted here.
    """
    n = len(sentences)
    remaining = list(range(n))
    chosen: List[int] = []
    used = 0
    while remaining:
        cands = [i for i in remaining if not chosen or used + sent_tokens[i] <= budget]
        if not cands:
            break
        subsets = [sorted(chosen + [i]) for i in cands]
        scores = np.asarray(score_subset(subsets), dtype=np.float64)
        top = float(scores.max())

        # Depth-2 lookahead when no single sentence helps. Complementary pairs
        # -- two sentences that are only useful together -- have zero marginal
        # gain individually, so plain greedy can never reach them. This is
        # supermodularity, which a submodular/greedy formulation cannot express;
        # a one-step lookahead recovers the pairs at O(n^2) per stalled step,
        # and is only paid when greedy has actually stalled.
        base = float(score_subset([sorted(chosen)])[0]) if chosen else 0.0
        if pair_lookahead and top - base <= tie_eps and len(cands) > 1:
            pairs, meta = [], []
            for a in range(len(cands)):
                for b in range(a + 1, len(cands)):
                    i, j = cands[a], cands[b]
                    if used + sent_tokens[i] + sent_tokens[j] <= budget:
                        pairs.append(sorted(chosen + [i, j])); meta.append((i, j))
            if pairs:
                ps = np.asarray(score_subset(pairs), dtype=np.float64)
                if float(ps.max()) - base > tie_eps:
                    i, j = meta[int(np.argmax(ps))]
                    for pick in (i, j):
                        chosen.append(pick); used += sent_tokens[pick]
                        remaining.remove(pick)
                    if used >= budget:
                        break
                    continue

        # Tie-break away from redundancy: when several sentences buy the same
        # improvement, prefer the one least similar to what is already selected,
        # otherwise near-duplicates get picked simply for being first in index
        # order and a slot is wasted on information already present.
        near = [k for k in range(len(cands)) if top - scores[k] <= tie_eps]
        if len(near) > 1 and emb is not None and chosen:
            E = np.asarray(emb, dtype=np.float64)
            nrm = np.linalg.norm(E, axis=1, keepdims=True); nrm[nrm == 0] = 1.0
            En = E / nrm
            sims = [float(np.max(En[cands[k]] @ En[np.asarray(chosen)].T))
                    for k in near]
            best = near[int(np.argmin(sims))]
        else:
            best = int(np.argmax(scores))
        pick = cands[best]
        chosen.append(pick)
        used += sent_tokens[pick]
        remaining.remove(pick)
        if used >= budget:
            break
    return chosen or [0]


# ---------------------------------------------------------------------------
# 2. Marginal-gain student
# ---------------------------------------------------------------------------
@dataclass
class MarginalGainHead:
    """Scores g(i | S): the utility of adding sentence i to partial set S."""

    state: dict
    mu: np.ndarray
    sigma: np.ndarray
    val_acc: float = 0.0      # step-wise agreement with the oracle's choice

    def features(self, emb: np.ndarray, cand: Sequence[int],
                 chosen: Sequence[int], pos: np.ndarray, length: np.ndarray,
                 centrality: np.ndarray, budget_left: float) -> np.ndarray:
        """Per-candidate features, including interaction with the current set."""
        return _features(emb, cand, chosen, pos, length, centrality, budget_left)

    def score(self, emb, cand, chosen, pos, length, centrality, budget_left):
        import torch
        x = self.features(emb, cand, chosen, pos, length, centrality, budget_left)
        x = (x - self.mu) / self.sigma
        m = getattr(self, "_cached", None)
        if m is None:                      # built once; greedy calls this per step
            m = _build(x.shape[1], self.state)
            object.__setattr__(self, "_cached", m)
        with torch.no_grad():
            return m(torch.from_numpy(x).float()).squeeze(-1).numpy()


def _nz(v: np.ndarray) -> np.ndarray:
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(v)


def _features(emb, cand, chosen, pos, length, centrality, budget_left):
    """[embedding, position, length, centrality, max/mean sim to chosen, |S|, budget].

    The similarity-to-chosen terms are the whole point: they are what lets the
    scorer say "this sentence is good, but you already have one like it".
    """
    E = np.asarray(emb, dtype=np.float64)
    norm = np.linalg.norm(E, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    En = E / norm
    c = np.asarray(cand, dtype=int)
    X = E[c]
    p, ln, cen = _nz(np.asarray(pos, float)), _nz(np.asarray(length, float)), \
        _nz(np.asarray(centrality, float))

    if len(chosen):
        sims = En[c] @ En[np.asarray(chosen, dtype=int)].T      # (n_cand, |S|)
        s_max = sims.max(axis=1)
        s_mean = sims.mean(axis=1)
    else:
        s_max = np.zeros(len(c))
        s_mean = np.zeros(len(c))

    extra = np.stack([p[c], ln[c], cen[c], s_max, s_mean,
                      np.full(len(c), len(chosen) / max(len(pos), 1)),
                      np.full(len(c), budget_left)], axis=1)
    return np.concatenate([X, extra], axis=1)


def _build(d_in: int, state=None, hidden: int = 64):
    import torch.nn as nn
    m = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    if state is not None:
        m.load_state_dict(state)
    m.eval()
    return m


def _pad_steps(steps, mu, sigma):
    """Stack variable-length candidate lists into one padded tensor + mask.

    Each greedy step offers a different number of candidates, which is why the
    first implementation looped one optimizer update per step. Padding to the
    longest list and masking the rest turns the whole epoch into a handful of
    batched matrix multiplies; on a loaded machine that is the difference
    between minutes and hours, because the per-step loop spends its time in
    Python and framework overhead rather than arithmetic.
    """
    import torch
    n = len(steps)
    m = max(f.shape[0] for f, _ in steps)
    d = steps[0][0].shape[1]
    X = np.zeros((n, m, d), dtype=np.float32)
    mask = np.zeros((n, m), dtype=bool)
    y = np.zeros(n, dtype=np.int64)
    for i, (f, t) in enumerate(steps):
        k = f.shape[0]
        X[i, :k] = ((f - mu) / sigma).astype(np.float32)
        mask[i, :k] = True
        y[i] = t
    return (torch.from_numpy(X), torch.from_numpy(mask), torch.from_numpy(y))


def _train_choice_model(steps, hidden, epochs, lr, val_frac, seed, batch=256):
    """Shared batched trainer: pick the oracle's choice among candidates."""
    import torch
    import torch.nn as nn

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    X_all = np.concatenate([f for f, _ in steps], axis=0)
    mu, sigma = X_all.mean(0), X_all.std(0)
    sigma[sigma < 1e-6] = 1.0

    X, mask, y = _pad_steps(steps, mu, sigma)
    idx = rng.permutation(len(steps))
    n_val = max(1, int(val_frac * len(steps)))
    vi = torch.from_numpy(idx[:n_val].copy())
    fi = torch.from_numpy(idx[n_val:].copy())

    model = nn.Sequential(nn.Linear(X.shape[-1], hidden), nn.ReLU(),
                          nn.Linear(hidden, 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    neg_inf = torch.finfo(torch.float32).min

    for _ in range(epochs):
        perm = fi[torch.randperm(len(fi))]
        model.train()
        for b0 in range(0, len(perm), batch):
            b = perm[b0:b0 + batch]
            logits = model(X[b]).squeeze(-1)
            logits = logits.masked_fill(~mask[b], neg_inf)
            loss = nn.functional.cross_entropy(logits, y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        lg = model(X[vi]).squeeze(-1).masked_fill(~mask[vi], neg_inf)
        acc = float((lg.argmax(-1) == y[vi]).float().mean())
    return model, mu, sigma, acc


def fit_marginal_head(docs: Sequence[dict], hidden: int = 64, epochs: int = 20,
                      lr: float = 1e-3, val_frac: float = 0.2, seed: int = 0
                      ) -> MarginalGainHead:
    """Train g(i|S) to reproduce the oracle's greedy choices.

    Each prefix of the oracle's ordered pick list is one training step: among
    the sentences still available, the oracle's next pick should score highest.
    That is a cross-entropy over candidates — "predict the largest marginal
    gain" — and it is optimised in batches rather than one step at a time.
    """
    steps = []
    for d in docs:
        chosen, used = [], 0
        avail = list(range(len(d["pos"])))
        for pick in d["chosen"]:
            cands = [i for i in avail
                     if not chosen or used + d["tokens"][i] <= d["budget"]]
            if pick not in cands or len(cands) < 2:
                break
            f = _features(d["emb"], cands, chosen, d["pos"], d["length"],
                          d["centrality"],
                          max(0.0, 1.0 - used / max(d["budget"], 1)))
            steps.append((f, cands.index(pick)))
            chosen.append(pick); used += d["tokens"][pick]; avail.remove(pick)
    if not steps:
        raise ValueError("no usable greedy steps to train on")
    model, mu, sigma, acc = _train_choice_model(
        steps, hidden, epochs, lr, val_frac, seed)
    return MarginalGainHead(
        state={k: v.clone() for k, v in model.state_dict().items()},
        mu=mu, sigma=sigma, val_acc=acc)


# ---------------------------------------------------------------------------
# 3. Greedy inference
# ---------------------------------------------------------------------------
def greedy_select(head: MarginalGainHead, emb: np.ndarray, tokens: Sequence[int],
                  budget: int, pos: np.ndarray, length: np.ndarray,
                  centrality: np.ndarray) -> List[int]:
    """Select sentences by repeatedly adding the largest predicted marginal gain."""
    n = emb.shape[0]
    avail, chosen, used = list(range(n)), [], 0
    while avail:
        cands = [i for i in avail if not chosen or used + tokens[i] <= budget]
        if not cands:
            break
        s = head.score(emb, cands, chosen, pos, length, centrality,
                       max(0.0, 1.0 - used / max(budget, 1)))
        pick = cands[int(np.argmax(s))]
        chosen.append(pick); used += tokens[pick]; avail.remove(pick)
        if used >= budget:
            break
    return sorted(chosen) or [0]


# ---------------------------------------------------------------------------
# STOP policy
# ---------------------------------------------------------------------------
# The oracle halts when no remaining sentence improves teacher agreement, but a
# scorer trained only on the sentences it *chose* never sees that decision. The
# measured consequence is that the learned selector fills the token budget with
# sentences the oracle deliberately refused, and ends up worse than not pruning.
#
# The fix is to make stopping an action the model can choose. Each greedy step
# becomes a choice over {remaining candidates} + {STOP}: the oracle's trajectory
# supplies a positive example for every pick, and its final step supplies the
# one positive example for STOP. Same cross-entropy, one extra column.

def _stop_row(n_feat: int, n_chosen: int, n_total: int, budget_left: float
              ) -> np.ndarray:
    """Feature row standing for "add nothing further".

    Content features are zero — STOP is not a sentence — and only the state
    features carry signal, which is exactly what the decision depends on: how
    much has been selected and how much budget is left.
    """
    row = np.zeros((1, n_feat), dtype=np.float64)
    row[0, -2] = n_chosen / max(n_total, 1)
    row[0, -1] = budget_left
    return row


def fit_marginal_head_stop(docs: Sequence[dict], hidden: int = 64,
                           epochs: int = 20, lr: float = 1e-3,
                           val_frac: float = 0.2, seed: int = 0
                           ) -> "MarginalGainHead":
    """Like :func:`fit_marginal_head`, but STOP is a learnable action.

    Each step's candidate list is [remaining sentences] + [STOP]. The target is
    the oracle's next pick, or the STOP column at the step where the oracle
    stopped — the one example the plain version never sees.
    """
    steps = []
    for d in docs:
        chosen, used = [], 0
        avail = list(range(len(d["pos"])))
        for pick in list(d["chosen"]) + [None]:      # None = the stop decision
            cands = [i for i in avail
                     if not chosen or used + d["tokens"][i] <= d["budget"]]
            if not cands:
                break
            bl = max(0.0, 1.0 - used / max(d["budget"], 1))
            f = _features(d["emb"], cands, chosen, d["pos"], d["length"],
                          d["centrality"], bl)
            f = np.concatenate(
                [f, _stop_row(f.shape[1], len(chosen), len(d["pos"]), bl)], axis=0)
            if pick is None:
                steps.append((f, len(cands)))        # STOP is the last column
                break
            if pick not in cands:
                break
            steps.append((f, cands.index(pick)))
            chosen.append(pick); used += d["tokens"][pick]; avail.remove(pick)
    if not steps:
        raise ValueError("no usable greedy steps to train on")
    model, mu, sigma, acc = _train_choice_model(
        steps, hidden, epochs, lr, val_frac, seed)
    h = MarginalGainHead(
        state={k: v.clone() for k, v in model.state_dict().items()},
        mu=mu, sigma=sigma, val_acc=acc)
    object.__setattr__(h, "has_stop", True)
    return h


def greedy_select_stop(head, emb: np.ndarray, tokens: Sequence[int], budget: int,
                       pos: np.ndarray, length: np.ndarray,
                       centrality: np.ndarray,
                       max_sentences: Optional[int] = None) -> List[int]:
    """Greedy selection that may choose to stop before the budget is spent."""
    n = emb.shape[0]
    avail, chosen, used = list(range(n)), [], 0
    while avail:
        if max_sentences is not None and len(chosen) >= max_sentences:
            break
        cands = [i for i in avail if not chosen or used + tokens[i] <= budget]
        if not cands:
            break
        bl = max(0.0, 1.0 - used / max(budget, 1))
        f = _features(emb, cands, chosen, pos, length, centrality, bl)
        f = np.concatenate([f, _stop_row(f.shape[1], len(chosen), n, bl)], axis=0)
        import torch
        x = (f - head.mu) / head.sigma
        m = getattr(head, "_cached", None)
        if m is None:
            m = _build(x.shape[1], head.state)
            object.__setattr__(head, "_cached", m)
        with torch.no_grad():
            s = m(torch.from_numpy(x).float()).squeeze(-1).numpy()
        k = int(np.argmax(s))
        if k == len(cands):                 # STOP won
            break
        pick = cands[k]
        chosen.append(pick); used += tokens[pick]; avail.remove(pick)
        if used >= budget:
            break
    return sorted(chosen) or [0]
