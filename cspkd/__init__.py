"""CSP-KD: clustering-based sentence pruning for multi-teacher distillation.

An independent reimplementation of the CSP-KD paper. Every number this package
produces is measured here; none is carried over from the paper's tables.
"""

from .config import (
    DistillConfig, ExperimentConfig, GraphConfig, PruneConfig, TrainConfig,
    from_dict,
)
from .graph import (
    PruneResult, adaptive_k, build_knn_graph, cosine_affinity,
    detect_communities, prune_document, select_representatives,
)
from .ensemble import (
    EnsembleOut, entropy_weights, fuse, fuse_embeddings,
    renormalize_encoder_only, teacher_disagreement,
)
from .losses import (
    AdaptiveWeights, LossConfig, LossOut, hard_loss, kd_loss,
    prunediff_loss, total_loss,
)
from .salience import (
    combine_scores, sentence_evidence, sentence_logits,
)
from .utils import pick_device, save_json, load_json, set_seed, setup_logging

__all__ = [
    # config
    "DistillConfig", "ExperimentConfig", "GraphConfig", "PruneConfig",
    "TrainConfig", "from_dict",
    # graph / pruning
    "PruneResult", "adaptive_k", "build_knn_graph", "cosine_affinity",
    "detect_communities", "prune_document", "select_representatives",
    # teacher fusion
    "EnsembleOut", "entropy_weights", "fuse", "fuse_embeddings",
    "renormalize_encoder_only", "teacher_disagreement",
    # objective
    "combine_scores", "sentence_evidence", "sentence_logits",
    "AdaptiveWeights", "LossConfig", "LossOut", "hard_loss", "kd_loss",
    "prunediff_loss", "total_loss",
    # utils
    "pick_device", "save_json", "load_json", "set_seed", "setup_logging",
]
