"""Shared helpers for the SSL baselines (GRACE / GraphMAE / GraphMAE2).

Kept dependency-free of the model logic so each baseline is a thin, readable
single file. All helpers operate on the canonical ``Data`` contract used across
the project (``data.x`` features, ``data.edge_index`` [2, E] adjacency).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# graph / feature augmentation (GRACE-style, also used for GraphMAE re-mask)
# --------------------------------------------------------------------------- #
def drop_edge(edge_index: torch.Tensor, rate: float) -> torch.Tensor:
    """Randomly remove a ``rate`` fraction of edges; always keep at least one."""
    if rate <= 0:
        return edge_index
    E = edge_index.size(1)
    keep = torch.rand(E, device=edge_index.device) > rate
    if int(keep.sum()) == 0:
        keep[torch.randint(0, E, (1,), device=edge_index.device)] = True
    return edge_index[:, keep]


def drop_feature(x: torch.Tensor, rate: float) -> torch.Tensor:
    """Zero a ``rate`` fraction of feature *dimensions* (column-wise, all nodes)."""
    if rate <= 0:
        return x
    drop = torch.rand(x.size(1), device=x.device) < rate
    out = x.clone()
    out[:, drop] = 0.0
    return out


def norm_adj(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Symmetric normalized adjacency D^-1/2 (A+I) D^-1/2 as a sparse tensor."""
    from torch_geometric.utils import add_self_loops, degree

    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index[0], edge_index[1]
    d_inv = degree(col, num_nodes=num_nodes, dtype=torch.float).pow(-0.5)
    d_inv[torch.isinf(d_inv)] = 0.0
    return torch.sparse_coo_tensor(
        edge_index, d_inv[row] * d_inv[col], (num_nodes, num_nodes)
    ).coalesce()


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #
def sce_loss(x: torch.Tensor, y: torch.Tensor, alpha: float = 3.0) -> torch.Tensor:
    """Scaled cosine error (GraphMAE reconstruction loss).

        SCE = mean( (1 - cos(x, y))^alpha )
    """
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    return (1.0 - (x * y).sum(dim=-1)).pow(alpha).mean()


# --------------------------------------------------------------------------- #
# heads
# --------------------------------------------------------------------------- #
class ProjectionHead(nn.Module):
    """Two-layer MLP projection head used by GRACE (ELU non-linearity)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, in_dim)
        self.fc2 = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc2(F.elu(self.fc1(x)))
