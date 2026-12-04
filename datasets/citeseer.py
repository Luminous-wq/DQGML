
from torch_geometric.datasets import Planetoid

from .loader import _finalize


def load(root: str = "./data"):
    ds = Planetoid(root=f"{root}/Planetoid", name="CiteSeer")
    data = ds[0]
    return _finalize(data, ds.num_features, ds.num_classes)
