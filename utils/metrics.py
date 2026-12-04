import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    normalized_mutual_info_score,
    adjusted_rand_score,
    roc_auc_score,
)
from scipy.optimize import linear_sum_assignment

def evaluate_linear_probe(
    z: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    val_mask: np.ndarray = None,
    max_iter: int = 3000,
    Cs=(0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
):
    if val_mask is not None and int(val_mask.sum()) > 0:
        best_c, best_val = 1.0, -1.0
        for c in Cs:
            clf = LogisticRegression(max_iter=max_iter, C=c, solver="lbfgs")
            clf.fit(z[train_mask], y[train_mask])
            val_acc = accuracy_score(y[val_mask], clf.predict(z[val_mask]))
            if val_acc > best_val:
                best_val, best_c = val_acc, c
        C = best_c
    else:
        C = 1.0

    clf = LogisticRegression(max_iter=max_iter, C=C, solver="lbfgs")
    clf.fit(z[train_mask], y[train_mask])

    result = {}
    for split_name, mask in (("val", val_mask), ("test", test_mask)):
        if mask is None or mask.sum() == 0:
            continue
        preds = clf.predict(z[mask])
        result[f"{split_name}_accuracy"] = accuracy_score(y[mask], preds)
        result[f"{split_name}_macro_f1"] = f1_score(y[mask], preds, average="macro")
        result[f"{split_name}_micro_f1"] = f1_score(y[mask], preds, average="micro")
    return result

def evaluate_link_scores(pos_scores: np.ndarray, neg_scores: np.ndarray):
    labels = np.concatenate([np.ones_like(pos_scores), np.zeros_like(neg_scores)])
    scores = np.concatenate([pos_scores, neg_scores])
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    return {"auc": float(auc), "ap": float(ap)}

def best_map_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = y_true.shape[0]
    assert y_pred.shape[0] == n

    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    cost = np.zeros((classes.size, clusters.size), dtype=int)
    for i, c in enumerate(classes):
        for j, k in enumerate(clusters):
            cost[i, j] = np.sum((y_true == c) & (y_pred == k))
    row_ind, col_ind = linear_sum_assignment(-cost)
    correct = cost[row_ind, col_ind].sum()
    return float(correct) / n


def evaluate_clustering(y_true: np.ndarray, y_pred: np.ndarray):
    return {
        "acc": best_map_accuracy(y_true, y_pred),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
    }
