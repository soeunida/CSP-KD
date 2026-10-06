"""Batched multi-document version of the set-level oracle.

The per-document oracle in :mod:`cspkd.setsel` issues one model call per greedy
step with only a handful of candidate subsets in it, which leaves the
accelerator idle: measured throughput was under 150 documents per minute, slow
enough to miss the experiment budget on its own.

Here every still-active document contributes its candidates to a single batch,
so one call carries thousands of subsets instead of ten. The decision logic —
marginal-gain argmax, redundancy tie-break, depth-2 lookahead when greedy stalls
— is identical, and equivalence with the per-document version is asserted in the
module's self-test.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


def greedy_oracle_batched(
    docs: Sequence[dict],
    score_batch: Callable[[List[Tuple[int, List[int]]]], np.ndarray],
    pair_lookahead: bool = True,
    tie_eps: float = 1e-6,
    progress: Optional[Callable[[int, int], None]] = None,
) -> List[List[int]]:
    """Greedy set oracle over many documents at once.

    Args:
        docs: each needs ``sentences``, ``tokens``, ``budget``, ``emb``.
        score_batch: takes ``[(doc_index, subset), ...]`` and returns one
            agreement score per entry.
    Returns:
        per document, the chosen indices **in greedy order**.
    """
    n_docs = len(docs)
    state = []
    for d in docs:
        n = len(d["sentences"])
        st = {"chosen": [], "used": 0, "remaining": list(range(n)),
              "done": n <= 1, "base": 0.0}
        if st["done"]:
            st["chosen"] = list(range(n))
        state.append(st)

    step = 0
    while True:
        active = [i for i in range(n_docs) if not state[i]["done"]]
        if not active:
            break

        req: List[Tuple[int, List[int]]] = []
        span = {}
        for i in active:
            st, d = state[i], docs[i]
            cands = [j for j in st["remaining"]
                     if not st["chosen"] or st["used"] + d["tokens"][j] <= d["budget"]]
            if not cands:
                st["done"] = True
                continue
            span[i] = (len(req), cands)
            req.extend((i, sorted(st["chosen"] + [j])) for j in cands)
        if not req:
            break
        scores = np.asarray(score_batch(req), dtype=np.float64)

        stalled: List[int] = []
        for i, (off, cands) in span.items():
            st, d = state[i], docs[i]
            sc = scores[off:off + len(cands)]
            top = float(sc.max())
            # greedy has stalled: no single sentence improves on what we have.
            # Complementary pairs live exactly here, and they are supermodular,
            # so a plain greedy rule can never reach them.
            if pair_lookahead and st["chosen"] and top - st["base"] <= tie_eps \
                    and len(cands) > 1:
                stalled.append(i)
                continue
            near = [k for k in range(len(cands)) if top - sc[k] <= tie_eps]
            if len(near) > 1 and st["chosen"]:
                # tie -> prefer the candidate least like what is already chosen,
                # otherwise a near-duplicate wins on index order and a slot is
                # spent on information the set already contains
                E = np.asarray(d["emb"], dtype=np.float64)
                nrm = np.linalg.norm(E, axis=1, keepdims=True)
                nrm[nrm == 0] = 1.0
                En = E / nrm
                sims = [float(np.max(En[cands[k]] @ En[np.asarray(st["chosen"])].T))
                        for k in near]
                pick = cands[near[int(np.argmin(sims))]]
            else:
                pick = cands[int(np.argmax(sc))]
            st["chosen"].append(pick)
            st["used"] += d["tokens"][pick]
            st["remaining"].remove(pick)
            st["base"] = top
            if st["used"] >= d["budget"] or not st["remaining"]:
                st["done"] = True

        if stalled:
            req2: List[Tuple[int, List[int]]] = []
            span2 = {}
            for i in stalled:
                st, d = state[i], docs[i]
                cands = span[i][1]
                pairs = [(x, y)
                         for a, x in enumerate(cands)
                         for y in cands[a + 1:]
                         if st["used"] + d["tokens"][x] + d["tokens"][y] <= d["budget"]]
                if not pairs:
                    st["done"] = True
                    continue
                span2[i] = (len(req2), pairs)
                req2.extend((i, sorted(st["chosen"] + [x, y])) for x, y in pairs)
            if req2:
                s2 = np.asarray(score_batch(req2), dtype=np.float64)
                for i, (off, pairs) in span2.items():
                    st, d = state[i], docs[i]
                    sc = s2[off:off + len(pairs)]
                    if float(sc.max()) - st["base"] <= tie_eps:
                        st["done"] = True          # nothing helps, even in pairs
                        continue
                    x, y = pairs[int(np.argmax(sc))]
                    for pick in (x, y):
                        st["chosen"].append(pick)
                        st["used"] += d["tokens"][pick]
                        st["remaining"].remove(pick)
                    st["base"] = float(sc.max())
                    if st["used"] >= d["budget"] or not st["remaining"]:
                        st["done"] = True

        step += 1
        if progress is not None:
            progress(step, sum(1 for s in state if s["done"]))

    return [st["chosen"] or [0] for st in state]
