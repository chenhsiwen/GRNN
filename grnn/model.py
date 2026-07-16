"""Graph Reconstructable Neural Network (GRNN).

Single layer (Theorem `grnn`):

    GRNN^(l)(v_i) = MLP( (1 + eps) h_i^(l-1) + sum_{j in N(i)} w_j h_j^(l-1) )

with self-embedding weight eps = ||w||_1 / 2. Together with a nearly orthogonal
input (|x_i^T x_j| < delta) and the condition 4 / (13 ||w||_1^2) > delta, the
layer provably separates linked from unlinked pairs, i.e. preserves graph
reconstructability.

Standard GNNs are special cases determined by the neighbor weights w_j and the
resulting ||w||_1:
  * GCN / mean / random-walk : normalized weights, ||w||_1 ~ 1  -> eps ~ 0.5
  * GIN / sum                : unnormalized,       ||w||_1 = D  -> eps = D / 2

The MLP is a trainable linear map followed by ReLU. The paper's theory studies
the unitary-W case (Definition 6); orthogonal initialization [saxe2014exact]
starts training in that regime, so we offer it as an option.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _aggregate(h: torch.Tensor, a_norm: torch.Tensor, eps: float) -> torch.Tensor:
    """(1 + eps) h_i + sum_{j in N(i)} w_j h_j, with w_j stored in a_norm (no self-loops)."""
    neigh = torch.sparse.mm(a_norm, h) if a_norm.is_sparse else a_norm @ h
    return (1.0 + eps) * h + neigh


class GRNNLayer(nn.Module):
    """One GRNN message-passing layer.

    Args:
        in_dim, out_dim: feature dimensions.
        eps: self-embedding weight; if None it is set to ``w_l1 / 2``.
        w_l1: the aggregation budget ||w||_1 of the (fixed) normalized adjacency.
        orthogonal_init: initialize the linear map as (near-)unitary.
    """

    def __init__(self, in_dim: int, out_dim: int, *, eps: float | None = None,
                 w_l1: float = 1.0, orthogonal_init: bool = True):
        super().__init__()
        self.eps = float(w_l1 / 2.0 if eps is None else eps)
        self.lin = nn.Linear(in_dim, out_dim, bias=True)
        self.act = nn.ReLU()
        if orthogonal_init:
            nn.init.orthogonal_(self.lin.weight)
            nn.init.zeros_(self.lin.bias)

    def forward(self, h: torch.Tensor, a_norm: torch.Tensor, *, activate: bool = True) -> torch.Tensor:
        z = self.lin(_aggregate(h, a_norm, self.eps))
        return self.act(z) if activate else z


class GRNN(nn.Module):
    """Stacked GRNN encoder producing node embeddings.

    Reconstructability is preserved across layers (Theorem `multi`); the last
    layer omits the nonlinearity so the inner-product decoder sees raw embeddings.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int = 2, *,
                 eps: float | None = None, w_l1: float = 1.0,
                 orthogonal_init: bool = True):
        super().__init__()
        assert num_layers >= 1
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList([
            GRNNLayer(dims[l], dims[l + 1], eps=eps, w_l1=w_l1,
                      orthogonal_init=orthogonal_init)
            for l in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        h = x
        last = len(self.layers) - 1
        for l, layer in enumerate(self.layers):
            h = layer(h, a_norm, activate=(l != last))
        return h
