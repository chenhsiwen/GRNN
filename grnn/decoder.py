"""Inner-product decoder and reconstructability metrics.

The decoder class D_tau (Definition 2 of the revision): score a pair by
s(i, j) = <h_i, h_j>, apply a strictly increasing calibration phi, and predict
an edge iff phi(s(i, j)) >= tau for a single global threshold tau. Because the
class is invariant to phi, all metrics below use phi = id.
"""
from __future__ import annotations

import torch


def pair_scores(h: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """Inner-product scores s(i,j)=<h_i,h_j> for `pairs` of shape (P, 2)."""
    return (h[pairs[:, 0]] * h[pairs[:, 1]]).sum(dim=-1)


@torch.no_grad()
def reconstruction_margin(h: torch.Tensor, edge_pairs: torch.Tensor,
                          nonedge_pairs: torch.Tensor) -> float:
    """Strict separation margin  min S^+ - max S^-  (Proposition `reconstruct`(i)).

    > 0  iff the graph is perfectly reconstructable by a single-threshold rule.
    """
    s_pos = pair_scores(h, edge_pairs)
    s_neg = pair_scores(h, nonedge_pairs)
    return (s_pos.min() - s_neg.max()).item()


@torch.no_grad()
def roc_auc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Rank-based ROC-AUC (ties counted as 0.5); no external dependency."""
    pos = pos_scores.reshape(-1)
    neg = neg_scores.reshape(-1)
    n_pos, n_neg = pos.numel(), neg.numel()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    alls = torch.cat([pos, neg])
    order = torch.argsort(alls)
    ranks = torch.empty_like(order, dtype=torch.double)
    ranks[order] = torch.arange(1, alls.numel() + 1, dtype=torch.double)
    # average ranks for ties
    _, inv, counts = torch.unique(alls, return_inverse=True, return_counts=True)
    sums = torch.zeros(counts.numel(), dtype=torch.double).scatter_add_(0, inv, ranks)
    ranks = (sums / counts)[inv]
    rank_pos = ranks[:n_pos].sum()
    auc = (rank_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return auc.item()
