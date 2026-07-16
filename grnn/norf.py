"""Nearly Orthogonal Random Features (NORF).

Implements Definition (Sec. 5.1) of the GRNN paper: a set of node features
{x_i} in R^d such that |<x_i, x_j>| < delta for all i != j, with delta -> 0.

Following high-dimensional geometry, O(exp(d)) nearly orthogonal vectors exist
in R^d [ball1997elementary], so d = O(log |V|) already exceeds the O(|V|)
distinct vectors we need. We realize NORF by sampling |V| points uniformly
from the unit sphere [vershynin2010introduction], which is the classical
orthogonal-random-features sampler [yu2016orthogonal]; the contribution of the
paper is the reconstructability analysis, not the sampler itself.
"""
from __future__ import annotations

import math

import torch


def sample_norf(num_nodes: int, dim: int, *, generator: torch.Generator | None = None,
                device=None, dtype=torch.float32) -> torch.Tensor:
    """Sample `num_nodes` NORF vectors uniformly from the unit sphere in R^dim.

    Returns a (num_nodes, dim) tensor with unit-norm rows.
    """
    x = torch.randn(num_nodes, dim, generator=generator, device=device, dtype=dtype)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return x


def suggested_dim(num_nodes: int, delta: float = 0.16, w_l1: float = 1.0) -> int:
    """A practical NORF dimension.

    Corollary (dimension): reconstructability needs d = O(||w||_1^4 log(|V|/delta)).
    For normalized aggregation (||w||_1 ~ 1) this is a few dozen dims; we return a
    small constant-factor version and round up to a power of two for convenience.
    """
    raw = (w_l1 ** 4) * math.log(max(num_nodes, 2) / max(delta, 1e-6))
    d = max(16, int(4 * raw))
    return 1 << (d - 1).bit_length()  # next power of two


@torch.no_grad()
def max_coherence(x: torch.Tensor) -> float:
    """Empirical orthogonality level delta_hat = max_{i!=j} |<x_i, x_j>|.

    This is the quantity audited against the sufficient threshold 4/(13 ||w||_1^2).
    O(|V|^2) memory; intended for small graphs / sanity checks only.
    """
    g = x @ x.t()
    g.fill_diagonal_(0.0)
    return g.abs().max().item()
