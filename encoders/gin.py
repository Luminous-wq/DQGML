import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv


def _mlp(in_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.BatchNorm1d(out_dim),
        nn.Linear(out_dim, out_dim),
    )


class GINEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5, train_eps=True):
        super().__init__()
        self.dropout = dropout
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList(
            [GINConv(_mlp(dims[i], dims[i + 1]), train_eps=train_eps)
             for i in range(num_layers)]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(d) for d in dims[1:]])

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x
