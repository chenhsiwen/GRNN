"""Reconstructability sanity check (no training).

Demonstrates the core claim of Theorem `grnn`: with NORF inputs and the GRNN
self-embedding weight eps = ||w||_1 / 2, a single untrained forward pass already
separates edges from non-edges by inner product, i.e. the strict separation
margin  min S^+ - max S^-  is positive (Proposition `reconstruct`(i)).

We contrast:
  * GRNN with eps = ||w||_1 / 2   (should give a positive margin), vs.
  * plain aggregation with eps = 0 (self-embedding removed; margin collapses).

Run:  python reconstruct_demo.py
"""
from __future__ import annotations

import torch

from grnn import (GRNNLayer, max_coherence, normalize_adj, reconstruction_margin,
                  sample_norf, sbm_graph)
from grnn.data import _undirected_unique, sample_negative_pairs
import numpy as np


def main():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    # small graph so we can enumerate exact pairs
    edge_index, _ = sbm_graph([60, 60], p=0.15, q=0.01, seed=0)
    n = 120
    a_norm, w_l1 = normalize_adj(edge_index, n, mode="sym")

    dim = 256
    x = sample_norf(n, dim, generator=gen)
    print(f"NORF: n={n}, d={dim}, empirical coherence delta_hat = {max_coherence(x):.4f}")
    print(f"sufficient threshold 4/(13*||w||_1^2) = {4 / (13 * w_l1 ** 2):.4f}  (||w||_1={w_l1:.3f})")

    edges = _undirected_unique(edge_index)
    pos_set = {(int(a), int(b)) for a, b in edges.tolist()}
    neg = sample_negative_pairs(n, pos_set, edges.size(0) * 5, rng=np.random.default_rng(0))

    for eps, tag in [(w_l1 / 2, f"GRNN (eps=||w||_1/2={w_l1 / 2:.3f})"),
                     (0.0, "no self-embedding (eps=0)")]:
        layer = GRNNLayer(dim, dim, eps=eps, w_l1=w_l1, orthogonal_init=True)
        with torch.no_grad():
            h = layer(x, a_norm, activate=False)
        margin = reconstruction_margin(h, edges, neg)
        verdict = "reconstructable" if margin > 0 else "NOT separable"
        print(f"  {tag:38s} margin = {margin:+.4f}  -> {verdict}")


if __name__ == "__main__":
    main()
