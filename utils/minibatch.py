from __future__ import annotations


def expand_num_neighbors(num_neighbors, num_layers: int):
    if isinstance(num_neighbors, int):
        return [num_neighbors] * num_layers
    nn = list(num_neighbors)
    if not nn:
        nn = [10]
    if len(nn) < num_layers:
        nn = nn + [nn[-1]] * (num_layers - len(nn))
    return nn[:num_layers]


def get_minibatch_cfg(cfg: dict) -> dict:
    mb = cfg.get("minibatch", {}) or {}
    return mb if isinstance(mb, dict) else {}


def use_minibatch(cfg: dict) -> bool:
    return int(get_minibatch_cfg(cfg).get("batch_size", 0)) > 0


def build_train_loader(data, cfg: dict):
    from torch_geometric.loader import NeighborLoader

    mb = get_minibatch_cfg(cfg)
    num_layers = int(cfg.get("num_layers", 2))
    num_neighbors = expand_num_neighbors(mb.get("num_neighbors", [10, 10]), num_layers)
    return NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=int(mb.get("batch_size", 1024)),
        shuffle=bool(mb.get("shuffle", True)),
        num_workers=int(mb.get("num_workers", 0)),
    )


def build_eval_loader(data, cfg: dict, num_layers: int | None = None):
    from torch_geometric.loader import NeighborLoader

    mb = get_minibatch_cfg(cfg)
    if num_layers is None:
        num_layers = int(cfg.get("num_layers", 2))
    eval_nn = expand_num_neighbors(mb.get("eval_num_neighbors", [-1]), num_layers)
    return NeighborLoader(
        data,
        num_neighbors=eval_nn,
        batch_size=int(mb.get("eval_batch_size", 4096)),
        shuffle=False,
        num_workers=int(mb.get("num_workers", 0)),
    )
