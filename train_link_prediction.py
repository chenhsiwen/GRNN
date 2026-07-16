"""Link-prediction demo for GRNN + NORF under the standard edge-masking protocol.

Pipeline (mirrors the experimental protocol, Sec. 5.1):
  1. generate an SBM graph;
  2. mask val/test edges (removed from message passing -> no leakage);
  3. build NORF inputs (optionally concatenated with contextual features);
  4. encode with GRNN;
  5. train the decoder D_tau with 1:1 negatives via BCE on the inner-product score;
  6. report held-out ROC-AUC.

Run:  python train_link_prediction.py
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from grnn import (GRNN, link_split, normalize_adj, pair_scores, roc_auc,
                  sample_norf, sbm_graph, suggested_dim)


def evaluate(h, pos, neg):
    s_pos = pair_scores(h, pos)
    s_neg = pair_scores(h, neg)
    return roc_auc(s_pos, s_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="nodes (two equal communities)")
    ap.add_argument("--p", type=float, default=0.05, help="intra-community edge prob")
    ap.add_argument("--q", type=float, default=0.005, help="inter-community edge prob")
    ap.add_argument("--dim", type=int, default=0, help="NORF dim (0 = auto)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--agg", choices=["sym", "rw", "sum"], default="sym")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    # 1. graph
    sizes = [args.n // 2, args.n - args.n // 2]
    edge_index, labels = sbm_graph(sizes, args.p, args.q, seed=args.seed)
    num_nodes = int(labels.numel())

    # 2. split (mask val/test edges out of the message-passing graph)
    split = link_split(edge_index, num_nodes, seed=args.seed)
    a_norm, w_l1 = normalize_adj(split["train_edge_index"], num_nodes, mode=args.agg)

    # 3. NORF inputs
    dim = args.dim or suggested_dim(num_nodes, w_l1=w_l1)
    x = sample_norf(num_nodes, dim, generator=gen)

    # 4-5. encoder + decoder training
    model = GRNN(dim, args.hidden, args.layers, w_l1=w_l1)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    train_pos, train_neg = split["train_pos"], split["train_neg"]
    y = torch.cat([torch.ones(train_pos.size(0)), torch.zeros(train_neg.size(0))])
    pairs = torch.cat([train_pos, train_neg], dim=0)

    best_val, best_test = 0.0, 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        h = model(x, a_norm)
        logits = pair_scores(h, pairs)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        opt.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                h = model(x, a_norm)
                val = evaluate(h, split["val_pos"], split["val_neg"])
                test = evaluate(h, split["test_pos"], split["test_neg"])
            if val >= best_val:
                best_val, best_test = val, test
            print(f"epoch {epoch:4d}  loss {loss.item():.4f}  "
                  f"val AUC {val:.4f}  test AUC {test:.4f}")

    print(f"\n||w||_1 = {w_l1:.3f}  eps = {w_l1 / 2:.3f}  NORF dim = {dim}")
    print(f"best val AUC {best_val:.4f}  ->  test AUC {best_test:.4f}")


if __name__ == "__main__":
    main()
