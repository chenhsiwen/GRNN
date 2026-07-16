"""Graph generation, normalized adjacency, and edge-masking splits.

Everything is self-contained (torch + numpy) so the demos run without any
dataset download. The SBM generator matches the setting of Theorem `sbm`.
"""
from __future__ import annotations

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Graph generation
# --------------------------------------------------------------------------- #
def sbm_graph(sizes, p: float, q: float, *, seed: int = 0):
    """Undirected stochastic block model.

    Args:
        sizes: list of community sizes, e.g. [500, 500].
        p: intra-community edge probability.
        q: inter-community edge probability (p > q for assortative).
    Returns:
        edge_index: LongTensor (2, E) with both (i, j) and (j, i).
        labels: LongTensor (N,) community assignment.
    """
    rng = np.random.default_rng(seed)
    n = int(sum(sizes))
    labels = np.concatenate([np.full(s, k) for k, s in enumerate(sizes)])
    rows, cols = [], []
    for i in range(n):
        for j in range(i + 1, n):
            prob = p if labels[i] == labels[j] else q
            if rng.random() < prob:
                rows += [i, j]
                cols += [j, i]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    return edge_index, torch.tensor(labels, dtype=torch.long)


# --------------------------------------------------------------------------- #
# Normalized adjacency (holds the neighbor weights w_j; no self-loops)
# --------------------------------------------------------------------------- #
def normalize_adj(edge_index: torch.Tensor, num_nodes: int, mode: str = "sym"):
    """Return a sparse normalized adjacency and its aggregation budget ||w||_1.

    mode:
      'sym' : D^{-1/2} A D^{-1/2}   (GCN)        -> ||w||_1 ~ 1
      'rw'  : D^{-1} A              (mean / APPNP)-> ||w||_1 = 1
      'sum' : A                     (GIN)         -> ||w||_1 = max degree
    """
    row, col = edge_index
    deg = torch.zeros(num_nodes).scatter_add_(0, row, torch.ones(row.numel()))
    deg_safe = deg.clamp_min(1.0)
    if mode == "sym":
        dinv = deg_safe.pow(-0.5)
        vals = dinv[row] * dinv[col]
    elif mode == "rw":
        vals = (1.0 / deg_safe)[row]
    elif mode == "sum":
        vals = torch.ones(row.numel())
    else:
        raise ValueError(f"unknown mode {mode!r}")
    a = torch.sparse_coo_tensor(edge_index, vals, (num_nodes, num_nodes)).coalesce()
    # ||w||_1 = maximum absolute row sum of the neighbor weights
    row_sum = torch.zeros(num_nodes).scatter_add_(0, a.indices()[0], a.values().abs())
    w_l1 = float(row_sum.max().item()) if row_sum.numel() else 1.0
    return a, w_l1


# --------------------------------------------------------------------------- #
# Edge-masking split for link prediction (standard protocol)
# --------------------------------------------------------------------------- #
def _undirected_unique(edge_index: torch.Tensor) -> torch.Tensor:
    """Collapse a symmetric edge_index into unique unordered pairs i<j, shape (M,2)."""
    r, c = edge_index
    mask = r < c
    return torch.stack([r[mask], c[mask]], dim=1)


def sample_negative_pairs(num_nodes: int, positive: set, num_samples: int,
                          *, rng: np.random.Generator) -> torch.Tensor:
    """Sample `num_samples` unordered non-edges not in `positive` (a set of (i,j), i<j)."""
    out = []
    while len(out) < num_samples:
        i = int(rng.integers(num_nodes))
        j = int(rng.integers(num_nodes))
        if i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in positive:
            continue
        out.append((a, b))
    return torch.tensor(out, dtype=torch.long)


def link_split(edge_index: torch.Tensor, num_nodes: int, *, val_frac: float = 0.05,
               test_frac: float = 0.10, seed: int = 0):
    """Mask a fraction of edges for validation/testing.

    Test/val positive edges are removed from the message-passing graph so the
    encoder never sees them (leakage check). Equal numbers of negative pairs are
    sampled once and shared across methods.

    Returns a dict with the training `edge_index` (symmetric) and pos/neg pair
    tensors (shape (*, 2)) for train/val/test.
    """
    rng = np.random.default_rng(seed)
    pos = _undirected_unique(edge_index)                 # (M, 2)
    m = pos.size(0)
    perm = torch.tensor(rng.permutation(m), dtype=torch.long)
    n_test = int(round(test_frac * m))
    n_val = int(round(val_frac * m))
    test_pos = pos[perm[:n_test]]
    val_pos = pos[perm[n_test:n_test + n_val]]
    train_pos = pos[perm[n_test + n_val:]]

    pos_set = {(int(a), int(b)) for a, b in pos.tolist()}
    neg = sample_negative_pairs(num_nodes, pos_set, n_test + n_val + train_pos.size(0), rng=rng)
    test_neg = neg[:n_test]
    val_neg = neg[n_test:n_test + n_val]
    train_neg = neg[n_test + n_val:]

    # message-passing graph = training edges only, made symmetric
    tr = train_pos.t()
    train_edge_index = torch.cat([tr, tr.flip(0)], dim=1)

    return {
        "train_edge_index": train_edge_index,
        "train_pos": train_pos, "train_neg": train_neg,
        "val_pos": val_pos, "val_neg": val_neg,
        "test_pos": test_pos, "test_neg": test_neg,
    }
