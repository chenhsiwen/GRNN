"""Minimal reference implementation of GRNN (Graph Reconstructable Neural Network).

Modules:
    norf     - Nearly Orthogonal Random Features (Sec. 5.1)
    model    - GRNN layer / encoder (Theorem `grnn`, `multi`)
    decoder  - inner-product decoder D_tau, reconstruction margin, ROC-AUC
    data     - SBM graph, normalized adjacency, edge-masking split
"""
from .norf import sample_norf, suggested_dim, max_coherence
from .model import GRNN, GRNNLayer
from .decoder import pair_scores, reconstruction_margin, roc_auc
from .data import sbm_graph, normalize_adj, link_split

__all__ = [
    "sample_norf", "suggested_dim", "max_coherence",
    "GRNN", "GRNNLayer",
    "pair_scores", "reconstruction_margin", "roc_auc",
    "sbm_graph", "normalize_adj", "link_split",
]
