from __future__ import annotations

from datasets.loader import generate_random_splits
from utils.metrics import evaluate_linear_probe
from .eval_utils import get_embeddings, summarize, format_summary


def _get_masks(data, cfg, seed_offset: int):
    has_public = all(
        getattr(data, m, None) is not None and int(getattr(data, m).sum()) > 0
        for m in ("train_mask", "test_mask")
    )
    force_random = bool(cfg.get("force_random_split", False))
    if has_public and not force_random:
        train_mask = data.train_mask.cpu().numpy()
        test_mask = data.test_mask.cpu().numpy()
        val_mask = getattr(data, "val_mask", None)
        val_mask = val_mask.cpu().numpy() if val_mask is not None and int(val_mask.sum()) > 0 else None
        return train_mask, test_mask, val_mask

    d = generate_random_splits(
        data.clone(),
        label_rate=cfg.get("label_rate", 0.1),
        seed=cfg.get("seed", 42) + seed_offset,
    )
    return (
        d.train_mask.cpu().numpy(),
        d.test_mask.cpu().numpy(),
        d.val_mask.cpu().numpy(),
    )


def evaluate_node_classification(model, data, cfg: dict):
    Z = get_embeddings(model, data, which=cfg.get("eval_embedding", "z"))
    y = data.y.cpu().numpy()
    runs = int(cfg.get("eval_runs", 5))
    has_public = all(
        getattr(data, m, None) is not None and int(getattr(data, m).sum()) > 0
        for m in ("train_mask", "test_mask")
    )
    if has_public and not cfg.get("force_random_split", False):
        runs = 1
    
    results = []
    for r in range(runs):
        train_mask, test_mask, val_mask = _get_masks(data, cfg, r)
        results.append(
            evaluate_linear_probe(Z, y, train_mask, test_mask, val_mask=val_mask)
        )

    stats = summarize(results)
    return stats, format_summary(stats, "Node Classification")
