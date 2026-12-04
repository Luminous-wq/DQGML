"""GAT shared encoder."""
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2,
                 dropout=0.5, heads=8, out_heads=1):
        super().__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if num_layers == 1:
            self.convs.append(
                GATConv(in_dim, out_dim, heads=out_heads, concat=False, dropout=dropout)
            )
            return
        self.convs.append(GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout))
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout)
            )
        # final layer averages its heads so output dim == out_dim exactly
        self.convs.append(
            GATConv(hidden_dim * heads, out_dim, heads=out_heads, concat=False, dropout=dropout)
        )

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < self.num_layers - 1:
                x = F.elu(x)
        return x

    def forward_features(self, x, edge_index):
        """Return the representation immediately before the output layer.

        GAT applies input dropout before its first attention layer, so a
        one-layer encoder returns that dropped-out final-layer input (equal to
        the original features in evaluation mode).  Deeper encoders include
        the same hidden attention and ELU operations as :meth:`forward`.
        """
        x = F.dropout(x, p=self.dropout, training=self.training)
        for i, conv in enumerate(self.convs):
            if i == self.num_layers - 1:
                return x
            x = F.elu(conv(x, edge_index))
        raise RuntimeError("GATEncoder has no convolution layers")
