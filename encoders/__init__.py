from .gcn import GCNEncoder  # noqa: F401
from .gat import GATEncoder  # noqa: F401
from .gin import GINEncoder  # noqa: F401
from .graphsage import GraphSAGEEncoder  # noqa: F401


def build_encoder(name: str, in_dim: int, hidden_dim: int, out_dim: int,
                  num_layers: int = 2, dropout: float = 0.5,
                  gat_heads: int = 8, gat_out_heads: int = 1):
    """Factory returning a shared encoder with forward(x, edge_index) -> [N, d]."""
    name = name.lower()
    if name == "gcn":
        return GCNEncoder(in_dim, hidden_dim, out_dim, num_layers, dropout)
    if name == "gat":
        return GATEncoder(
            in_dim, hidden_dim, out_dim, num_layers, dropout,
            heads=gat_heads, out_heads=gat_out_heads,
        )
    if name == "gin":
        return GINEncoder(in_dim, hidden_dim, out_dim, num_layers, dropout)
    if name == "graphsage":
        return GraphSAGEEncoder(in_dim, hidden_dim, out_dim, num_layers, dropout)
    raise ValueError(f"Unknown encoder: {name}")
