"""Configuration dataclasses for CSP-KD.

Every hyper-parameter the paper names lives here with the paper's default, so a
run is fully described by one serialisable object. Fields whose value the draft
does *not* pin down are marked `# UNSPECIFIED IN DRAFT` with the choice we made.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class GraphConfig:
    """Sentence graph processor (Sec. 4.5 / Algorithm 1)."""

    k_min: int = 2
    k_max: int = 10
    # union: keep edge if either endpoint ranks the other in its top-k.
    # mutual: keep only if both do (sparser). Algorithm 1 allows either.
    symmetrize: Literal["union", "mutual"] = "union"
    clustering: Literal["louvain", "kmeans", "agglomerative", "none"] = "louvain"
    # Louvain resolution; >1 yields more, smaller communities. Used by the
    # cluster-granularity ablation (Fig. 7a).
    resolution: float = 1.0
    n_clusters: int | None = None  # kmeans/agglomerative only; None -> silhouette
    # PageRank restricted to the community subgraph (matches Algorithm 1 line 10)
    # or computed once on the whole graph and read off per community.
    centrality_scope: Literal["subgraph", "global"] = "subgraph"
    pagerank_alpha: float = 0.85
    seed: int = 42

    # Budget rule for sentence selection.
    #   "per_cluster" -> paper Eq. 21: n_j = max(1, ceil(r|C_j|)). The floor and
    #                    the ceiling make r a lower bound on retention, not a
    #                    budget; measured, it leaves most short documents intact.
    #   "global"      -> keep exactly max(1, round(r*N)) sentences per document,
    #                    apportioned across communities by largest remainder.
    budget: Literal["per_cluster", "global"] = "global"

    # Weight on task evidence when ranking sentences: 0 = centrality only (the
    # paper), 1 = evidence only. Evidence is a per-sentence score of how well
    # the sentence alone reproduces the document's teacher prediction; see
    # cspkd.salience. Centrality measures typicality, which is a summarisation
    # criterion, not a classification one.
    evidence_weight: float = 0.0
    evidence_mode: Literal["support", "agreement"] = "support"


@dataclass
class PruneConfig:
    """Sentence pruning."""

    # Fraction of sentences retained *within each cluster*: n_j = max(1, ceil(r|C_j|)).
    # Because of the max(1, .), the realised token-retention rate is >= r.
    ratio: float = 0.7
    method: Literal[
        "csp", "random", "entropy", "attention", "length", "lat", "none"
    ] = "csp"
    min_sentences: int = 1  # never prune a document below this many sentences
    graph: GraphConfig = field(default_factory=GraphConfig)
    # Where sentence embeddings come from. "teacher" = entropy-weighted fusion of
    # encoder teachers (training-time, Sec. 4.2). "lightweight" = a small encoder,
    # which is what the deployment story in Sec. 4.1 assumes.
    embedder: Literal["teacher", "lightweight"] = "teacher"
    lightweight_model: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class DistillConfig:
    """Losses and adaptive weighting (Sec. 4.3-4.4)."""

    temperature: float = 2.0  # UNSPECIFIED IN DRAFT: tau never given a value
    alpha_base: float = 1.0
    gamma_base: float = 0.5
    beta: float = 1.0  # teacher-confidence sensitivity in Eq. (18)
    lam: float = 1.0  # drift sensitivity in the gamma update
    adaptive: bool = True
    alpha_clip: tuple[float, float] = (0.5, 2.0)
    gamma_clip: tuple[float, float] = (0.1, 1.0)
    ma_momentum: float = 0.9  # moving average for MA(L_PruneDiff)
    entropy_eps: float = 1e-8  # epsilon in the inverse-entropy weight
    # The draft writes KL(p_s(x_pruned) || p_s(x)) without saying which branch
    # carries gradient. Detaching the full-input branch is the standard
    # consistency-regularisation choice: the pruned prediction is pulled toward
    # the full one rather than the two meeting in the middle.
    prunediff_detach_full: bool = True


@dataclass
class TrainConfig:
    lr: float = 3e-5  # draft: [2,5]e-5
    weight_decay: float = 0.01
    batch_size: int = 16  # draft: [8,32]
    eval_batch_size: int = 32
    stage1_epochs: int = 3  # draft: 2-5 epochs total
    stage2_epochs: int = 3
    max_length: int = 256
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    fp16: bool = True
    num_workers: int = 2


@dataclass
class ExperimentConfig:
    dataset: str = "ag_news"
    teachers: list[str] = field(default_factory=lambda: ["bert-base-uncased"])
    student: str = "distilbert-base-uncased"
    seed: int = 42
    train_size: int | None = None  # None -> the dataset's registry default
    test_size: int | None = None
    val_fraction: float = 0.1
    output_dir: str = "results"
    tag: str = ""
    device: str | None = None
    splitter: Literal["regex", "nltk"] = "regex"
    teacher_cache_dir: str = "cache/teachers"
    # Teachers must be fine-tuned on the task before they can supervise; the
    # draft's Table 3 reports fine-tuned teacher accuracies.
    teacher_ckpt_dir: str = "checkpoints/teachers"
    prune: PruneConfig = field(default_factory=PruneConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def name(self) -> str:
        t = "+".join(_short(t) for t in self.teachers)
        base = f"{self.dataset}__{t}__{_short(self.student)}__seed{self.seed}"
        return f"{base}__{self.tag}" if self.tag else base


def _short(model_id: str) -> str:
    return model_id.rstrip("/").split("/")[-1]


def from_dict(d: dict[str, Any]) -> ExperimentConfig:
    """Rebuild a config from `to_dict()` output (used when resuming a run)."""
    d = dict(d)
    graph = GraphConfig(**d.get("prune", {}).pop("graph", {})) if "prune" in d else GraphConfig()
    prune = PruneConfig(**{**d.pop("prune", {}), "graph": graph})
    distill = DistillConfig(**d.pop("distill", {}))
    train = TrainConfig(**d.pop("train", {}))
    return ExperimentConfig(prune=prune, distill=distill, train=train, **d)
