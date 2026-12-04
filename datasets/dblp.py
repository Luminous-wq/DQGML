
from torch_geometric.datasets import CitationFull

from .loader import _finalize


def load(root: str = "./data"):
    ds = CitationFull(root=f"{root}/CitationFull", name="DBLP")
    data = ds[0]
    return _finalize(data, ds.num_features, ds.num_classes)
