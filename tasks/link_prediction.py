
from __future__ import annotations

import numpy as np
import torch

from utils.metrics import evaluate_link_scores
from .eval_utils import get_embeddings, summarize, format_summary

def _sample_negatives(N, num, edge_set, rng):
    out_u, out_v = [], []
    while len(out_u) < num:
        batch = max(num - len(out_u), 16)
        u = rng.randint(0, N, size=batch)
        v = rng.randint(0, N, size=batch)
        for a, b in zip(u, v):
            if a == b:
                continue
            key = (int(a), int(b)) if a < b else (int(b), int(a))
            if key in edge_set:
                continue
            out_u.append(int(a))
            out_v.append(int(b))
            if len(out_u) >= num:
                break
    return np.array(out_u), np.array(out_v)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _evaluate_random_split(Z, data, cfg, base_seed):
    N = Z.shape[0]
    ei = data.edge_index.cpu().numpy()
    runs = int(cfg.get("eval_runs", 5))
    train_frac = float(cfg.get("link_train_frac", 0.85))

    edge_set = set()
    for u, v in zip(ei[0], ei[1]):
        if u != v:
            edge_set.add((int(u), int(v)) if u < v else (int(v), int(u)))

    results = []
    for r in range(runs):
        rng = np.random.RandomState(base_seed + r)
        E = ei.shape[1]
        perm = rng.permutation(E)
        n_test = max(int((1.0 - train_frac) * E), 1)
        test_idx = perm[:n_test]
        pos_u, pos_v = ei[0, test_idx], ei[1, test_idx]

        neg_u, neg_v = _sample_negatives(N, n_test, edge_set, rng)

        pos_scores = _sigmoid((Z[pos_u] * Z[pos_v]).sum(axis=1))
        neg_scores = _sigmoid((Z[neg_u] * Z[neg_v]).sum(axis=1))

        results.append(evaluate_link_scores(pos_scores, neg_scores))

    stats = summarize(results)
    return stats, format_summary(stats, "Link Prediction")

def _dot_score(Z, edge):
    """Return inner-product scores for an edge array [E, 2]."""
    edge = np.asarray(edge, dtype=np.int64)
    return (Z[edge[:, 0]] * Z[edge[:, 1]]).sum(axis=1)


def _evaluate_edge_based(Z, split_edge, evaluator):
    """Collab / ppa / ddi / wiki2: fixed positive + negative edge pairs."""
    out = {}
    for split in ("valid", "test"):
        if split not in split_edge:
            continue
        pos_score = _dot_score(Z, split_edge[split]["edge"])
        neg_score = _dot_score(Z, split_edge[split]["edge_neg"])
        res = evaluator.eval({
            "y_pred_pos": torch.as_tensor(pos_score, dtype=torch.float32),
            "y_pred_neg": torch.as_tensor(neg_score, dtype=torch.float32),
        })
        for metric, val in res.items():
            out[f"{split}_{metric}"] = float(val)

        print(pos_score.mean(), pos_score.std())

        print(neg_score.mean(), neg_score.std())
    return out


def _evaluate_citation2(Z, split_edge, evaluator):
    out = {}
    for split in ("valid", "test"):
        if split not in split_edge:
            continue
        head = np.asarray(split_edge[split]["head"], dtype=np.int64)
        tail = np.asarray(split_edge[split]["tail"], dtype=np.int64)
        tail_neg = np.asarray(split_edge[split]["tail_neg"], dtype=np.int64)

        pos_score = (Z[head] * Z[tail]).sum(axis=1)
        neg_score = (Z[head][:, None, :] * Z[tail_neg]).sum(axis=2)

        res = evaluator.eval({
            "y_pred_pos": torch.as_tensor(pos_score, dtype=torch.float32),
            "y_pred_neg": torch.as_tensor(neg_score, dtype=torch.float32),
        })
        for metric, val in res.items():
            out[f"{split}_{metric}"] = float(val)
    return out


def _evaluate_ogbl(Z, data, cfg):
    from ogb.linkproppred import Evaluator

    dataset_name = cfg["dataset"].replace("_", "-")
    evaluator = Evaluator(name=dataset_name)
    split_edge = data.split_edge

    if dataset_name == "ogbl-citation2":
        results = _evaluate_citation2(Z, split_edge, evaluator)
    else:
        results = _evaluate_edge_based(Z, split_edge, evaluator)

    # OGB has a single fixed split; report std=0 so format_summary still works.
    stats = {k: {"mean": v, "std": 0.0} for k, v in results.items()}
    return stats, format_summary(stats, f"Link Prediction ({dataset_name})")

def evaluate_link_prediction(model, data, cfg: dict):
    Z = get_embeddings(model, data, which=cfg.get("eval_embedding", "z"))
    base_seed = int(cfg.get("seed", 42))

    if hasattr(data, "split_edge"):
        return _evaluate_ogbl(Z, data, cfg)
    return _evaluate_random_split(Z, data, cfg, base_seed)
