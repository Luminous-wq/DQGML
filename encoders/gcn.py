"""GCN shared encoder."""
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList(
            [GCNConv(dims[i], dims[i + 1]) for i in range(num_layers)]
        )

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            # Keep the classifier path numerically identical to the historical
            # implementation.  ``forward_features`` exposes this tensor without
            # changing which operations are applied to ``forward``.
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward_features(self, x, edge_index):
        """Return the representation immediately before the output layer.

        For a one-layer encoder there is no learned hidden layer, so this is
        the final layer input (the original feature matrix for GCN).  For two
        or more layers it includes the same ReLU/dropout operations as
        :meth:`forward` on every hidden layer.
        """
        for i, conv in enumerate(self.convs):
            if i == len(self.convs) - 1:
                return x
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        raise RuntimeError("GCNEncoder has no convolution layers")
