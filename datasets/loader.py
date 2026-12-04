from __future__ import annotations

import torch
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops, to_undirected


def _finalize(data: Data, num_features: int, num_classes: int) -> Data:
    data.x = data.x.float()
    if data.y is None:
        raise ValueError("Dataset must provide node labels y for evaluation.")
    if data.y is None:
        data.y = torch.zeros(data.num_nodes, dtype=torch.long)
    data.y = data.y.long().view(-1)
    edge_index = to_undirected(data.edge_index)
    edge_index, _ = remove_self_loops(edge_index)
    data.edge_index = edge_index
    data.num_features = num_features
    data.num_classes = num_classes
    return data


def generate_random_splits(
    data: Data,
    label_rate: float = 0.1,
    val_rate: float = 0.1,
    seed: int = 42,
) -> Data:
    g = torch.Generator().manual_seed(seed)
    N = data.num_nodes
    perm = torch.randperm(N, generator=g)
    n_train = int(round(label_rate * N))
    n_val = int(round(val_rate * N))
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    train_mask = torch.zeros(N, dtype=torch.bool)
    val_mask = torch.zeros(N, dtype=torch.bool)
    test_mask = torch.zeros(N, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return data


from . import cora, citeseer, pubmed, dblp, ogb_arxiv, ogbl, ogbn_products

DATASET_REGISTRY = {
    "cora": lambda root: cora.load(root),
    "citeseer": lambda root: citeseer.load(root),
    "pubmed": lambda root: pubmed.load(root),
    "dblp": lambda root: dblp.load(root),
    "ogbn_arxiv": lambda root: ogb_arxiv.load(root),
    "ogbl_collab": lambda root: ogbl.load_by_cfg_name("ogbl_collab", root),
    "ogbl_ppa": lambda root: ogbl.load_by_cfg_name("ogbl_ppa", root),
    "ogbl_citation2": lambda root: ogbl.load_by_cfg_name("ogbl_citation2", root),
    "ogbl_ddi": lambda root: ogbl.load_by_cfg_name("ogbl_ddi", root),
    "ogbl_wiki2": lambda root: ogbl.load_by_cfg_name("ogbl_wiki2", root),
    "ogbn_products": lambda root: ogbn_products.load(root),
}


def load_dataset(name: str, root: str = "./data", **kwargs) -> Data:
    name = name.lower()
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{name}'. Choose one of {sorted(DATASET_REGISTRY)}"
        )
    data = DATASET_REGISTRY[name](root)
    if getattr(data, "num_features", None) is None:
        data.num_features = data.x.size(1)
    if getattr(data, "num_classes", None) is None:
        data.num_classes = int(data.y.max().item()) + 1
    return data