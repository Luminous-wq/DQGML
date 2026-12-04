# from __future__ import annotations

# from sklearn.cluster import KMeans

# from utils.metrics import evaluate_clustering
# from .eval_utils import get_embeddings, summarize, format_summary

# _PROTO_MODES = ("proto", "proto_c", "proto_s", "proto_dual")


# def _prototype_assignment(model, data, mode: str):
#     out = model.embed(data)
#     Pc, Ps = out.get("Pc"), out.get("Ps")
#     if mode in ("proto", "proto_c"):
#         if Pc is None:
#             raise ValueError("proto/proto_c require Pc; this model has no community prototype bank")
#         P = Pc
#     elif mode == "proto_s":
#         if Ps is None:
#             raise ValueError("proto_s requires Ps; this model has no structural prototype bank")
#         P = Ps
#     elif mode == "proto_dual":
#         if Pc is None or Ps is None:
#             raise ValueError("proto_dual requires both Pc and Ps")
#         P = (Pc + Ps) / 2.0
#     else:
#         raise ValueError(f"unknown proto mode {mode!r}")
#     return P.argmax(1).cpu().numpy()


# def evaluate_community_detection(model, data, cfg: dict):
#     y = data.y.cpu().numpy()
#     n_clusters = int(data.num_classes)
#     runs = int(cfg.get("eval_runs", 5))
#     base_seed = int(cfg.get("seed", 42))
#     n_init = int(cfg.get("kmeans_n_init", 10))
#     mode = str(cfg.get("eval_embedding", "z")).lower()

#     if mode in _PROTO_MODES:
#         pred = _prototype_assignment(model, data, mode)
#         results = [evaluate_clustering(y, pred) for _ in range(runs)]
#         label = f"Community Detection [{mode}: argmax(P)]"
#     else:
#         Z = get_embeddings(model, data, which=mode)
#         results = []
#         for r in range(runs):
#             km = KMeans(n_clusters=n_clusters, random_state=base_seed + r, n_init=n_init)
#             pred = km.fit_predict(Z)
#             results.append(evaluate_clustering(y, pred))
#         label = f"Community Detection [{mode}: KMeans k={n_clusters}]"

#     stats = summarize(results)
#     return stats, format_summary(stats, label)

"""Downstream task: Community Detection (section 15).

    Z = (Z_A + Z_B) / 2
    KMeans (clusters = #classes) -> ACC (best mapping) / NMI / ARI
"""
from __future__ import annotations

from sklearn.cluster import KMeans

from utils.metrics import evaluate_clustering
from .eval_utils import get_embeddings, summarize, format_summary


def evaluate_community_detection(model, data, cfg: dict):
    Z = get_embeddings(model, data, which=cfg.get("eval_embedding", "z"))
    y = data.y.cpu().numpy()
    n_clusters = int(data.num_classes)
    runs = int(cfg.get("eval_runs", 5))
    base_seed = int(cfg.get("seed", 42))
    n_init = int(cfg.get("kmeans_n_init", 10))

    # print("community detection")
    # print(n_init)
    # print(runs)
    results = []
    for r in range(runs):
        km = KMeans(n_clusters=n_clusters, random_state=base_seed + r, n_init=n_init)
        pred = km.fit_predict(Z)
        results.append(evaluate_clustering(y, pred))

    # print(results)
    stats = summarize(results)

    # print(stats)
    return stats, format_summary(stats, "Community Detection")

