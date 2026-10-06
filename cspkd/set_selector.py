"""Set-level sentence selection: greedy marginal-gain scoring.

Why this exists
---------------
Independent per-sentence scoring cannot express two things a good subset needs:

* **redundancy** — two near-duplicate sentences both score high and both get
  picked, spending budget twice on one piece of evidence;
* **complementarity** — two sentences that are individually unremarkable but
  jointly decisive score low and neither is picked.

A teacher's *set* already accounts for both, so distilling it into independent
scores discards exactly the interaction that made it good. This module learns a
**marginal gain** instead: how much sentence *i* adds *given what is already
selected*, which is the smallest change to the representation that can express
redundancy at all.

Before believing any of that, measure the headroom
--------------------------------------------------
The argument above is a hypothesis, not a result. It is worth building only if a
set-level oracle actually beats a top-k oracle over the same independent scores.
:func:`greedy_oracle_set` builds the former by direct search against the teacher,
so the two can be compared before any student is trained. If they tie, sentence
interaction is not the bottleneck and no amount of set-level machinery will help.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------
# Oracle construction
# --------------------------------------------------------------------------
def greedy_oracle_set(
    n_sentences: int,
    sent_tokens: Sequence[int],
    budget: int,
    utility: Callable[[List[int]], float],
    max_steps: Optional[int] = None,
) -> tuple[list[int], list[list[int]]]:
    """Greedily grow a subset that maximises `utility`, under a token budget.

    `utility(S)` is evaluated on the *actual* reduced document (in the caller's
    case: the teacher's probability of the gold class given only those
    sentences), so redundancy and complementarity are captured by construction
    rather than assumed.

    Returns the chosen set and the trajectory — the candidate pool at each step
    with the chosen element first. The trajectory is the supervision signal for
    :func:`fit_set_scorer`: each step is a listwise "this one had the highest
    marginal gain" decision.
    """
    chosen: list[int] = []
    used = 0
    traj: list[list[int]] = []
    steps = max_steps if max_steps is not None else n_sentences
    for _ in range(steps):
        cand = [i for i in range(n_sentences)
                if i not in chosen and (not chosen or used + sent_tokens[i] <= budget)]
        if not cand:
            break
        gains = [utility(sorted(chosen + [i])) for i in cand]
        best = int(np.argmax(gains))
        # Record the pool with the winner first; downstream loss reads it as a
        # ranking over candidates at this state.
        traj.append([cand[best]] + [c for k, c in enumerate(cand) if k != best])
        chosen.append(cand[best])
        used += sent_tokens[cand[best]]
        if used >= budget:
            break
    return sorted(chosen), traj


# --------------------------------------------------------------------------
# Marginal-gain scorer
# --------------------------------------------------------------------------
def _set_features(emb: np.ndarray, extras, cand: Sequence[int], chosen: Sequence[int]) -> np.ndarray:
    """Features for each candidate given the current selection.

    Beyond the sentence's own embedding and structure, two terms carry the set
    interaction: similarity to the *closest* already-chosen sentence (the
    redundancy signal) and similarity to the set mean (a coarse coverage
    signal). With an empty selection both are zero, so the first pick reduces to
    independent scoring — which is the correct degenerate case.
    """
    pos, ln, pr = extras
    x = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    if len(chosen):
        sims = x[cand] @ x[list(chosen)].T          # (C, |S|)
        max_sim = sims.max(1)
        mean_sim = sims.mean(1)
        frac = len(chosen) / max(1, emb.shape[0])
    else:
        max_sim = np.zeros(len(cand))
        mean_sim = np.zeros(len(cand))
        frac = 0.0
    lnorm = np.asarray(ln, float)
    lnorm = lnorm / max(lnorm.max(), 1.0)
    return np.column_stack([
        emb[cand],
        np.asarray(pos)[cand, None],
        lnorm[cand, None],
        np.asarray(pr)[cand, None],
        max_sim[:, None],
        mean_sim[:, None],
        np.full((len(cand), 1), frac),
    ]).astype(np.float32)


@dataclass
class SetScorer:
    """Two-layer MLP over set-conditioned features."""

    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    d_in: int
    val_acc: float = float("nan")

    def score(self, emb: np.ndarray, extras, cand: Sequence[int],
              chosen: Sequence[int]) -> np.ndarray:
        f = _set_features(emb, extras, cand, chosen)
        h = np.maximum(f @ self.W1 + self.b1, 0.0)
        return (h @ self.W2 + self.b2).ravel()


def fit_set_scorer(embeddings, extras_list, trajectories, hidden: int = 64,
                   epochs: int = 20, lr: float = 1e-3, seed: int = 42,
                   val_frac: float = 0.15, weight_decay: float = 1e-4) -> SetScorer:
    """Fit the marginal-gain scorer on greedy trajectories (listwise softmax CE).

    Each trajectory step is one training example: given the state (what is
    already chosen) the model must rank the sentence the oracle picked above the
    rest of the pool. This is deliberately *not* regression onto a set utility —
    only the argmax matters at inference, and a utility regression spends
    capacity on differences that never affect a decision.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    feats: list[np.ndarray] = []
    for d, traj in enumerate(trajectories):
        if not traj:
            continue
        chosen: list[int] = []
        for step in traj:
            f = _set_features(embeddings[d], extras_list[d], step, chosen)
            feats.append(f)          # row 0 is the oracle's pick
            chosen.append(step[0])
    if not feats:
        raise ValueError("no trajectory steps to train on")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(feats))
    n_val = max(1, int(val_frac * len(feats)))
    val_idx, tr_idx = set(idx[:n_val].tolist()), idx[n_val:].tolist()

    d_in = feats[0].shape[1]
    net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    for ep in range(epochs):
        rng.shuffle(tr_idx)
        for i in tr_idx:
            f = torch.from_numpy(feats[i])
            if f.shape[0] < 2:
                continue
            logits = net(f).ravel()
            # target 0: the oracle's choice is row 0 by construction
            loss = nn.functional.cross_entropy(logits.unsqueeze(0),
                                               torch.zeros(1, dtype=torch.long))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    with torch.no_grad():
        hits = tot = 0
        for i in val_idx:
            f = torch.from_numpy(feats[i])
            if f.shape[0] < 2:
                continue
            hits += int(net(f).ravel().argmax().item() == 0)
            tot += 1
        val_acc = hits / tot if tot else float("nan")

    W1 = net[0].weight.detach().numpy().T.copy()
    b1 = net[0].bias.detach().numpy().copy()
    W2 = net[2].weight.detach().numpy().T.copy()
    b2 = net[2].bias.detach().numpy().copy()
    return SetScorer(W1, b1, W2, b2, d_in, val_acc=float(val_acc))


def greedy_select(scorer: SetScorer, emb: np.ndarray, extras,
                  sent_tokens: Sequence[int], budget: int) -> list[int]:
    """Serving-time selection: repeatedly add the highest marginal-gain sentence."""
    n = emb.shape[0]
    chosen: list[int] = []
    used = 0
    while True:
        cand = [i for i in range(n)
                if i not in chosen and (not chosen or used + sent_tokens[i] <= budget)]
        if not cand:
            break
        s = scorer.score(emb, extras, cand, chosen)
        pick = cand[int(np.argmax(s))]
        chosen.append(pick)
        used += sent_tokens[pick]
        if used >= budget:
            break
    return sorted(chosen)


def mmr_select(emb: np.ndarray, relevance: np.ndarray, sent_tokens: Sequence[int],
               budget: int, lam: float = 0.5) -> list[int]:
    """Maximal Marginal Relevance — the classical hand-tuned version of the same idea.

    F(S) = sum relevance(i) - lam * max_{j in S} sim(i, j), selected greedily.
    It needs no training, so it is the control that says whether the *learned*
    marginal gain is doing anything a one-line diversity penalty could not.
    """
    x = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    n = emb.shape[0]
    chosen: list[int] = []
    used = 0
    while True:
        cand = [i for i in range(n)
                if i not in chosen and (not chosen or used + sent_tokens[i] <= budget)]
        if not cand:
            break
        if chosen:
            pen = (x[cand] @ x[list(chosen)].T).max(1)
        else:
            pen = np.zeros(len(cand))
        pick = cand[int(np.argmax(relevance[cand] - lam * pen))]
        chosen.append(pick)
        used += sent_tokens[pick]
        if used >= budget:
            break
    return sorted(chosen)
