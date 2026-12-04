from __future__ import annotations

import torch
from torch_geometric.data import Data

from .loader import _finalize


def load(root: str = "./data"):
    from ogb.nodeproppred import NodePropPredDataset

    ds = NodePropPredDataset(name="ogbn-products", root=f"{root}/OGB")
    g, y = ds[0]                      
    data = Data(
        x=torch.as_tensor(g["node_feat"], dtype=torch.float),
        edge_index=torch.as_tensor(g["edge_index"], dtype=torch.long),
        y=torch.as_tensor(y, dtype=torch.long).view(-1),
    )

    split = ds.get_idx_split()
    N = data.num_nodes

    def _mask(idx):
        m = torch.zeros(N, dtype=torch.bool)
        m[torch.as_tensor(idx)] = True
        return m

    data.train_mask = _mask(split["train"])
    data.val_mask = _mask(split["valid"])  
    data.test_mask = _mask(split["test"])

    return _finalize(data, g["node_feat"].shape[1], int(data.y.max().item()) + 1)
