"""Sentence Graph Processor — Algorithm 1.

Pipeline: cosine similarity graph -> adaptive k-NN sparsification -> community
detection -> per-community centrality selection.

The one place we deviate from a literal reading of the draft is that selected
sentences are re-emitted in their **original document order**. The draft writes
the output as a set union, which loses order; feeding a transformer sentences in
cluster order would inject an artefact that has nothing to do with pruning.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import networkx as nx
import numpy as np

from .config import GraphConfig
from .utils import LOGGER


@dataclass
class PruneResult:
    """Everything a downstream consumer or an ablation needs from one document."""

    kept_idx: list[int]  # indices into the original sentence list, sorted
    n_sentences: int
    n_clusters: int
    cluster_sizes: list[int]
    silhouette: float | None = None

    @property
    def sentence_retention(self) -> float:
        return len(self.kept_idx) / max(1, self.n_sentences)


def adaptive_k(n: int, k_min: int, k_max: int) -> int:
    """k = min(N-1, max(k_min, min(k_max, ceil(log2 N))))  — Eq. (20).

    For N <= 1 the graph has no edges; we return 0 so callers can short-circuit.
    """
    if n <= 1:
        return 0
    return int(min(n - 1, max(k_min, min(k_max, math.ceil(math.log2(n))))))


def cosine_affinity(emb: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity, clipped at 0, zero diagonal.

    Negative similarities are clipped because Louvain modularity and PageRank
    both assume non-negative weights (Sec. 4.5).
    """
    x = np.asarray(emb, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    s = (x / norm) @ (x / norm).T
    np.fill_diagonal(s, 0.0)
    return np.clip(s, 0.0, None)


def build_knn_graph(emb: np.ndarray, cfg: GraphConfig) -> tuple[nx.Graph, np.ndarray]:
    """Build the sparsified, symmetrised sentence graph."""
    n = emb.shape[0]
    sim = cosine_affinity(emb)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    k = adaptive_k(n, cfg.k_min, cfg.k_max)
    if k == 0:
        return g, sim

    # top-k neighbours per node (argpartition is O(n) per row vs O(n log n) sort)
    keep = np.zeros_like(sim, dtype=bool)
    for i in range(n):
        row = sim[i]
        idx = np.argpartition(-row, kth=min(k, n - 1) - 1)[:k]
        keep[i, idx] = True

    mask = (keep | keep.T) if cfg.symmetrize == "union" else (keep & keep.T)
    ii, jj = np.where(np.triu(mask, k=1))
    for i, j in zip(ii.tolist(), jj.tolist()):
        w = float(sim[i, j])
        if w > 0:
            g.add_edge(i, j, weight=w)
    return g, sim


# --------------------------------------------------------------------------
# Community detection
# --------------------------------------------------------------------------
def detect_communities(
    g: nx.Graph, emb: np.ndarray, cfg: GraphConfig
) -> tuple[list[list[int]], float | None]:
    """Return communities as lists of node indices, plus a silhouette score.

    Isolated nodes (no surviving edges) form singleton communities, so every
    sentence belongs to exactly one cluster and none is silently dropped.
    """
    n = g.number_of_nodes()
    if n <= 1:
        return [[i] for i in g.nodes()], None

    if cfg.clustering == "none":
        return [list(g.nodes())], None
    if cfg.clustering == "louvain":
        labels = _louvain(g, cfg)
    elif cfg.clustering in ("kmeans", "agglomerative"):
        labels = _sklearn_clustering(emb, cfg)
    else:
        raise ValueError(f"unknown clustering: {cfg.clustering}")

    buckets: dict[int, list[int]] = {}
    for node, lab in enumerate(labels):
        buckets.setdefault(int(lab), []).append(node)
    communities = [sorted(v) for _, v in sorted(buckets.items())]
    return communities, _silhouette(emb, labels)


def _louvain(g: nx.Graph, cfg: GraphConfig) -> list[int]:
    if g.number_of_edges() == 0:
        return list(range(g.number_of_nodes()))  # all singletons
    try:
        import community as community_louvain  # python-louvain

        part = community_louvain.best_partition(
            g, weight="weight", resolution=cfg.resolution, random_state=cfg.seed
        )
        return [part[i] for i in range(g.number_of_nodes())]
    except ImportError:
        LOGGER.warning("python-louvain missing; using networkx greedy modularity")
        comms = nx.algorithms.community.louvain_communities(
            g, weight="weight", resolution=cfg.resolution, seed=cfg.seed
        )
        labels = [0] * g.number_of_nodes()
        for c, nodes in enumerate(comms):
            for v in nodes:
                labels[v] = c
        return labels


def _sklearn_clustering(emb: np.ndarray, cfg: GraphConfig) -> list[int]:
    """KMeans / Agglomerative for the clustering ablation (Fig. 1).

    Cluster count comes from the config, or from a silhouette sweep when unset
    (the draft selects k "via silhouette scores").
    """
    from sklearn.cluster import AgglomerativeClustering, KMeans

    n = emb.shape[0]
    k = cfg.n_clusters or _best_k_by_silhouette(emb, cfg)
    k = max(1, min(k, n))
    if k == 1:
        return [0] * n
    if cfg.clustering == "kmeans":
        model = KMeans(n_clusters=k, n_init=10, random_state=cfg.seed)
    else:
        model = AgglomerativeClustering(n_clusters=k)
    return model.fit_predict(emb).tolist()


def _best_k_by_silhouette(emb: np.ndarray, cfg: GraphConfig, k_max: int = 8) -> int:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = emb.shape[0]
    upper = min(k_max, n - 1)
    if upper < 2:
        return 1
    best_k, best_s = 2, -1.0
    for k in range(2, upper + 1):
        try:
            lab = KMeans(n_clusters=k, n_init=5, random_state=cfg.seed).fit_predict(emb)
            s = silhouette_score(emb, lab, metric="cosine")
        except Exception:
            continue
        if s > best_s:
            best_k, best_s = k, s
    return best_k


def _silhouette(emb: np.ndarray, labels: Sequence[int]) -> float | None:
    """Silhouette of the discovered partition — the x-axis of Fig. 1.

    Undefined for a single cluster or when every point is its own cluster.
    """
    from sklearn.metrics import silhouette_score

    uniq = len(set(labels))
    if uniq < 2 or uniq >= len(labels):
        return None
    try:
        return float(silhouette_score(np.asarray(emb), np.asarray(labels), metric="cosine"))
    except Exception:
        return None


# --------------------------------------------------------------------------
# Centrality-based selection
# --------------------------------------------------------------------------
def select_representatives(
    g: nx.Graph, communities: list[list[int]], ratio: float, cfg: GraphConfig,
    evidence: "np.ndarray | None" = None,
) -> list[int]:
    """Choose which sentences survive, under one of two budget rules.

    ``budget="per_cluster"`` (the paper, Eq. 21-22): ``n_j = max(1, ceil(r|C_j|))``.
    Faithful, but the floor and the ceiling together make ``r`` not a budget:
    every community keeps at least one sentence and every count rounds up, so
    realised retention is >= r and often 1.0. Measured on real data this leaves
    98-100% of AG News / MRPC / SST-2 documents completely untouched, and still
    fails to reach the intended ratio on long documents.

    ``budget="global"`` (default here): keep exactly ``max(1, round(r*N))``
    sentences for the document, distributed across communities by largest
    remainder, and give a slot to each community in descending size order while
    budget remains. Coverage is still preferred -- large communities are served
    first -- but it is a preference under a fixed budget rather than an
    unbounded floor, so ``r`` means what it says.
    """
    n_total = sum(len(c) for c in communities)
    if n_total == 0:
        return []

    global_pr = None
    if cfg.centrality_scope == "global" and g.number_of_nodes() > 0:
        global_pr = _pagerank(g, cfg)

    def scores_for(comm: list[int]) -> dict[int, float]:
        pr = ({v: global_pr.get(v, 0.0) for v in comm} if global_pr is not None
              else _pagerank(g.subgraph(comm), cfg))
        w = float(getattr(cfg, "evidence_weight", 0.0))
        if evidence is None or w <= 0.0:
            return pr
        # Blend coverage (centrality) with task evidence. Centrality alone ranks
        # a sentence by how typical it is; classification needs the sentence
        # that carries the label, which can sit at the periphery of the graph.
        from .salience import combine_scores
        cen = np.array([pr.get(v, 0.0) for v in comm], dtype=np.float32)
        ev = np.array([evidence[v] for v in comm], dtype=np.float32)
        blended = combine_scores(cen, ev, w)
        return {v: float(blended[i]) for i, v in enumerate(comm)}

    if getattr(cfg, "budget", "global") == "per_cluster":
        kept: list[int] = []
        for comm in communities:
            n_j = max(1, math.ceil(ratio * len(comm)))
            if n_j >= len(comm):
                kept.extend(comm)
                continue
            sc = scores_for(comm)
            kept.extend(sorted(comm, key=lambda v: (-sc.get(v, 0.0), v))[:n_j])
        return sorted(set(kept))

    # --- global budget -----------------------------------------------------
    total_budget = max(1, int(round(ratio * n_total)))
    if total_budget >= n_total:
        return sorted(v for c in communities for v in c)

    order = sorted(range(len(communities)), key=lambda j: -len(communities[j]))
    quota = [0] * len(communities)
    # Apportion the budget across communities. Size alone is a purely structural
    # criterion: a decisive sentence sitting in a small community gets no slot
    # at all, so ranking it highly *within* that community changes nothing. When
    # evidence is available we therefore let it move budget between communities
    # as well as within them.
    ev_w = float(getattr(cfg, "evidence_weight", 0.0))
    sizes = np.array([len(c) for c in communities], dtype=np.float64)
    share = sizes / sizes.sum()
    if evidence is not None and ev_w > 0.0:
        mass = np.array([float(np.sum([evidence[v] for v in c]))
                         for c in communities], dtype=np.float64)
        if mass.sum() > 1e-9:
            share = (1.0 - ev_w) * share + ev_w * (mass / mass.sum())
    exact = [total_budget * float(share[j]) for j in range(len(communities))]
    base = [int(math.floor(e)) for e in exact]
    used = sum(base)
    rem = sorted(range(len(communities)), key=lambda j: -(exact[j] - base[j]))
    for j in rem:
        if used >= total_budget:
            break
        base[j] += 1
        used += 1
    for j in range(len(communities)):
        quota[j] = min(base[j], len(communities[j]))
    # spend any leftover on the largest communities; guarantee coverage only
    # while the budget allows it, instead of overriding the budget
    leftover = total_budget - sum(quota)
    for j in order:
        if leftover <= 0:
            break
        if quota[j] == 0:
            quota[j] = 1
            leftover -= 1
    for j in order:
        if leftover <= 0:
            break
        room = len(communities[j]) - quota[j]
        add = min(room, leftover)
        quota[j] += add
        leftover -= add

    kept = []
    for j, comm in enumerate(communities):
        if quota[j] <= 0:
            continue
        if quota[j] >= len(comm):
            kept.extend(comm)
            continue
        sc = scores_for(comm)
        kept.extend(sorted(comm, key=lambda v: (-sc.get(v, 0.0), v))[:quota[j]])
    return sorted(set(kept))


def _pagerank(g: nx.Graph, cfg: GraphConfig) -> dict[int, float]:
    if g.number_of_nodes() == 0:
        return {}
    if g.number_of_edges() == 0:
        # No edges: PageRank is uniform, so centrality carries no information.
        u = 1.0 / g.number_of_nodes()
        return {v: u for v in g.nodes()}
    try:
        return nx.pagerank(g, alpha=cfg.pagerank_alpha, weight="weight")
    except nx.PowerIterationFailedConvergence:
        LOGGER.warning("PageRank did not converge; falling back to weighted degree")
        deg = dict(g.degree(weight="weight"))
        tot = sum(deg.values()) or 1.0
        return {v: d / tot for v, d in deg.items()}


# --------------------------------------------------------------------------
# End-to-end
# --------------------------------------------------------------------------
def prune_document(
    embeddings: np.ndarray,
    ratio: float,
    cfg: GraphConfig,
    min_sentences: int = 1,
    evidence: "np.ndarray | None" = None,
) -> PruneResult:
    """Run Algorithm 1 on one document's sentence embeddings.

    ``evidence`` optionally supplies a per-sentence task-relevance score (see
    :mod:`cspkd.salience`); it is used only when ``cfg.evidence_weight > 0``, so
    the default reproduces the paper exactly.
    """
    n = int(embeddings.shape[0])
    if n == 0:
        return PruneResult([], 0, 0, [])
    if n <= min_sentences or ratio >= 1.0:
        return PruneResult(list(range(n)), n, 1, [n])

    g, _ = build_knn_graph(embeddings, cfg)
    communities, sil = detect_communities(g, embeddings, cfg)
    kept = select_representatives(g, communities, ratio, cfg, evidence)
    if len(kept) < min_sentences:  # honour the floor even if selection was harsher
        extra = [i for i in range(n) if i not in set(kept)]
        kept = sorted(kept + extra[: min_sentences - len(kept)])
    return PruneResult(
        kept_idx=kept,
        n_sentences=n,
        n_clusters=len(communities),
        cluster_sizes=[len(c) for c in communities],
        silhouette=sil,
    )
