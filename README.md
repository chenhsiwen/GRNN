# GRNN — minimal reference implementation

A small, readable PyTorch implementation of **GRNN (Graph Reconstructable Neural
Network)** with **NORF (Nearly Orthogonal Random Features)**, following the paper
*"Graph Reconstructable Neural Networks: Retaining Structural Information to
Improve Graph Mining."* This is a teaching / sanity-check version, not the full
experimental suite.

## Idea in one paragraph

Identity features preserve topology but cost `O(|V|)` dimensions. **NORF** samples
`|V|` unit vectors from the sphere in `R^d` with `d = O(log|V|)`, so that
`|<x_i, x_j>| < delta`. A **GRNN** layer

```
h_i^(l) = MLP( (1 + eps) h_i^(l-1) + sum_{j in N(i)} w_j h_j^(l-1) )
```

with self-embedding weight `eps = ||w||_1 / 2` then provably keeps edges and
non-edges separable by the inner-product score `s(i,j) = <h_i, h_j>` (the decoder
class `D_tau`), as long as `4 / (13 ||w||_1^2) > delta`. Common GNNs are special
cases via the neighbor weights `w_j`: GCN/mean give `||w||_1 ~ 1` (`eps ~ 0.5`),
GIN gives `||w||_1 = D` (`eps = D/2`).

## Layout

```
grnn/
  norf.py      NORF sampler, dimension heuristic, empirical coherence
  model.py     GRNNLayer + GRNN encoder
  decoder.py   inner-product scores, reconstruction margin, ROC-AUC
  data.py      SBM generator, normalized adjacency, edge-masking split
train_link_prediction.py   standard masked-edge link-prediction demo
reconstruct_demo.py        untrained forward pass -> positive separation margin
```

## Install & run

```bash
pip install -r requirements.txt

# reconstructability check (no training): GRNN separates edges, eps=0 does not
python reconstruct_demo.py

# link prediction on a synthetic SBM graph
python train_link_prediction.py --n 1000 --p 0.05 --q 0.005 --agg sym
```

Key flags for `train_link_prediction.py`: `--agg {sym,rw,sum}` selects the
aggregation (`sym`/`rw` normalized -> `eps~0.5`; `sum` = GIN -> large `eps`),
`--dim` sets the NORF dimension (`0` = automatic `O(log|V|)`), `--layers`,
`--hidden`, `--epochs`.

## Notes / scope

- Uses a dense/sparse adjacency directly (no `torch_geometric` dependency);
  intended for small-to-medium graphs.
- `max_coherence` and the reconstruction margin are `O(|V|^2)`; use them on small
  graphs only.
- The final GRNN layer drops the ReLU so the decoder sees raw embeddings.
- Contextual features can be concatenated with NORF before the encoder; the demo
  uses NORF only.
