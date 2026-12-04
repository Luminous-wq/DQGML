"""Supervised GCN/GAT baselines for three downstream tasks.

Node classification and community detection share one label-supervised model:
cross-entropy is optimized on ``train_mask`` and the best validation-accuracy
checkpoint is restored.  Community detection then clusters the frozen
pre-output features from that model.  Link prediction is a separate supervised
edge-reconstruction run whose encoder can propagate messages only over train
positive edges.

The historical filename is kept for backwards compatibility; ``--encoder``
selects either GCN or GAT. ``ogbn_products`` defaults to a transductive
NeighborLoader lane with seed-row loss, fixed-seed finite-fanout validation,
CPU-stitched final inference, and MiniBatchKMeans community evaluation. Small
datasets retain the historical exact full-batch path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from datasets.loader import generate_random_splits, load_dataset  # noqa: E402
from encoders import build_encoder  # noqa: E402
from tasks.community_detection import evaluate_community_detection  # noqa: E402
from tasks.eval_utils import summarize  # noqa: E402
from utils.checkpoint import save_checkpoint  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.metrics import evaluate_link_scores  # noqa: E402
from utils.seed import set_seed  # noqa: E402
_old_load = torch.load
def patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _old_load(*args, **kwargs)

torch.load = patched_load

SUPPORTED_TASKS = (
    "node_classification",
    "community_detection",
    "link_prediction",
)

PRODUCTS_DATASETS = {"ogbn_products", "ogbn-products"}


def normalize_dataset_name(name: str) -> str:
    return "ogbn_products" if str(name).lower() in PRODUCTS_DATASETS else str(name).lower()


def parse_fanout(value, num_layers: int) -> list[int]:
    """Normalize ``15,10`` / ``[15,10]`` / an integer to one value per layer."""
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1")
    if isinstance(value, int):
        fanout = [int(value)]
    elif isinstance(value, (list, tuple)):
        fanout = [int(item) for item in value]
    else:
        text = str(value).strip().strip("[]()")
        fanout = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not fanout:
        raise ValueError("num_neighbors cannot be empty")
    if any(item == 0 or item < -1 for item in fanout):
        raise ValueError("num_neighbors values must be -1 or positive")
    if len(fanout) < num_layers:
        fanout.extend([fanout[-1]] * (num_layers - len(fanout)))
    return fanout[:num_layers]


def use_large_graph_path(args) -> bool:
    """Products defaults to sampling unless ``--full_batch`` explicitly opts out."""
    if bool(getattr(args, "full_batch", False)):
        return False
    return bool(getattr(args, "large_graph", False)) or str(args.dataset).lower() in PRODUCTS_DATASETS


def _has_split(data, name: str) -> bool:
    mask = getattr(data, f"{name}_mask", None)
    return mask is not None and int(mask.sum()) > 0


def ensure_splits(data, label_rate: float, val_rate: float, seed: int,
                  force_random: bool = False):
    """Return data with non-empty train/validation/test node masks."""
    if force_random or not all(_has_split(data, split) for split in ("train", "val", "test")):
        data = generate_random_splits(
            data, label_rate=label_rate, val_rate=val_rate, seed=seed
        )
    return data


def _split_indices(data, split: str) -> np.ndarray:
    mask = getattr(data, f"{split}_mask", None)
    if mask is None:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(mask.view(-1).cpu().numpy()).astype(np.int64, copy=False)


def _indices_sha256(indices: np.ndarray) -> str:
    values = np.asarray(indices, dtype="<i8")
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def _combined_split_hash(split_hashes: dict[str, str]) -> str:
    combined = hashlib.sha256()
    for split in ("train", "val", "test"):
        combined.update(split.encode("ascii") + b"\0")
        combined.update(bytes.fromhex(split_hashes[split]))
    return combined.hexdigest()


def _validate_split_index_sets(indices: dict[str, np.ndarray], num_nodes: int) -> dict:
    normalized = {}
    for split in ("train", "val", "test"):
        values = np.asarray(indices[split], dtype=np.int64).reshape(-1)
        if len(np.unique(values)) != len(values):
            raise ValueError(f"split manifest {split} indices contain duplicates")
        if np.any(values < 0) or np.any(values >= num_nodes):
            raise ValueError(f"split manifest {split} indices are out of range")
        normalized[split] = values
    overlap = {
        "train_val": int(np.intersect1d(normalized["train"], normalized["val"]).size),
        "train_test": int(np.intersect1d(normalized["train"], normalized["test"]).size),
        "val_test": int(np.intersect1d(normalized["val"], normalized["test"]).size),
    }
    if any(overlap.values()):
        raise ValueError(f"split manifest indices overlap: {overlap}")
    covered = int(sum(len(values) for values in normalized.values()))
    return {
        "coverage_count": covered,
        "unassigned_count": int(num_nodes) - covered,
        "coverage_complete": covered == int(num_nodes),
        "overlap_counts": overlap,
    }


def save_split_manifest(
    data, run_dir: str, source: str, split_seed: int, dataset: str,
    label_rate: float, val_rate: float,
) -> dict:
    """Persist exact node indices plus stable hashes for cross-method reuse."""
    os.makedirs(run_dir, exist_ok=True)
    indices = {split: _split_indices(data, split) for split in ("train", "val", "test")}
    validation = _validate_split_index_sets(indices, int(data.num_nodes))
    if source == "random_global_unstratified" and not validation["coverage_complete"]:
        raise ValueError("generated random train/val/test split must cover every node")
    indices_path = os.path.join(run_dir, "split_indices.npz")
    np.savez_compressed(indices_path, **{f"{key}_idx": value for key, value in indices.items()})
    split_hashes = {key: _indices_sha256(value) for key, value in indices.items()}
    manifest = {
        "schema_version": 1,
        "source": source,
        "dataset": normalize_dataset_name(dataset),
        "num_nodes": int(data.num_nodes),
        "split_seed": int(split_seed),
        "configured_rates": {
            "train": float(label_rate), "validation": float(val_rate),
            "test": float(1.0 - label_rate - val_rate),
        },
        "actual_rates": {
            key: float(len(value) / max(int(data.num_nodes), 1))
            for key, value in indices.items()
        },
        "generator": (
            "torch.Generator.manual_seed(split_seed) + torch.randperm"
            if source == "random_global_unstratified" else "dataset-provided indices"
        ),
        "counts": {key: int(len(value)) for key, value in indices.items()},
        "hashes_sha256": split_hashes,
        "split_hash": _combined_split_hash(split_hashes),
        "indices_artifact": os.path.basename(indices_path),
        "index_dtype": "int64",
        "validation": validation,
    }
    path = os.path.join(run_dir, "split_manifest.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def load_split_manifest(data, manifest_path: str, dataset: str):
    """Load, validate, hash-check, and apply one reusable split manifest."""
    manifest_path = os.path.abspath(manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    expected_dataset = normalize_dataset_name(dataset)
    if normalize_dataset_name(manifest.get("dataset", "")) != expected_dataset:
        raise ValueError(
            f"split manifest dataset mismatch: expected {expected_dataset!r}, "
            f"got {manifest.get('dataset')!r}"
        )
    if int(manifest.get("num_nodes", -1)) != int(data.num_nodes):
        raise ValueError("split manifest num_nodes does not match the loaded dataset")
    artifact = manifest.get("indices_artifact")
    if not artifact:
        raise ValueError("split manifest is missing indices_artifact")
    artifact_path = artifact if os.path.isabs(artifact) else os.path.join(
        os.path.dirname(manifest_path), artifact
    )
    with np.load(artifact_path, allow_pickle=False) as archive:
        indices = {
            split: np.asarray(archive[f"{split}_idx"], dtype=np.int64)
            for split in ("train", "val", "test")
        }
    validation = _validate_split_index_sets(indices, int(data.num_nodes))
    for split, values in indices.items():
        expected_hash = manifest.get("hashes_sha256", {}).get(split)
        if expected_hash != _indices_sha256(values):
            raise ValueError(f"split manifest {split} hash mismatch")
        if int(manifest.get("counts", {}).get(split, -1)) != len(values):
            raise ValueError(f"split manifest {split} count mismatch")
        mask = torch.zeros(int(data.num_nodes), dtype=torch.bool)
        mask[torch.as_tensor(values, dtype=torch.long)] = True
        setattr(data, f"{split}_mask", mask)
    if manifest.get("split_hash") != _combined_split_hash(
        {split: _indices_sha256(values) for split, values in indices.items()}
    ):
        raise ValueError("split manifest combined split_hash mismatch")
    loaded = dict(manifest)
    loaded["validation"] = validation
    loaded["loaded_from"] = manifest_path
    return data, loaded


def parse_tasks(tasks: str | None, task: str | None = None) -> list[str]:
    """Parse a comma-separated task list, with ``--task`` as a legacy override."""
    raw = task if task is not None else (tasks or "node_classification")
    parsed = []
    for item in raw.split(","):
        name = item.strip().lower()
        if not name:
            continue
        if name not in SUPPORTED_TASKS:
            expected = ", ".join(SUPPORTED_TASKS)
            raise ValueError(f"Unsupported supervised task {name!r}; expected one of {expected}")
        if name not in parsed:
            parsed.append(name)
    if not parsed:
        raise ValueError("At least one supervised task must be selected")
    return parsed


def validate_task_configuration(tasks: list[str], num_layers: int) -> None:
    """Validate task-specific architecture requirements before loading data."""
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1")
    if "community_detection" in tasks and num_layers < 2:
        raise ValueError(
            "community_detection requires num_layers >= 2: a one-layer "
            "encoder's forward_features is the unlearned output-layer input, "
            "but the supervised frozen-embedding protocol requires a learned "
            "hidden representation"
        )


@torch.no_grad()
def evaluate_splits(model, data):
    """Return accuracy and F1 metrics for every available node split."""
    model.eval()
    pred = model(data.x, data.edge_index).argmax(dim=1).cpu().numpy()
    y = data.y.view(-1).cpu().numpy()
    out = {}
    for split in ("train", "val", "test"):
        mask = getattr(data, f"{split}_mask", None)
        if mask is None or int(mask.sum()) == 0:
            continue
        mask = mask.view(-1).cpu().numpy().astype(bool)
        out[f"{split}_accuracy"] = float(accuracy_score(y[mask], pred[mask]))
        out[f"{split}_macro_f1"] = float(
            f1_score(y[mask], pred[mask], average="macro", zero_division=0)
        )
        out[f"{split}_micro_f1"] = float(
            f1_score(y[mask], pred[mask], average="micro", zero_division=0)
        )
    return out


def _as_summary(metrics: dict) -> dict:
    """Use the repository-wide ``{mean, std}`` result shape."""
    return {key: {"mean": float(value), "std": 0.0} for key, value in metrics.items()}


def _cpu_state_dict(model) -> dict:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _write_result(run_dir: str, task: str, result: dict) -> str:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f"results_{task}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return path


def train_supervised_node(model, data, args, logger):
    """Fit the node-label model and restore the best-validation checkpoint."""
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best_val = -1.0
    best_epoch = -1
    best_metrics = None
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(
            logits[data.train_mask], data.y.view(-1)[data.train_mask]
        )
        loss.backward()
        optimizer.step()

        metrics = evaluate_splits(model, data)
        val_acc = metrics.get("val_accuracy", -1.0)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_metrics = metrics
            best_state = _cpu_state_dict(model)
        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            summary = " ".join(
                f"{key}={value * 100:.2f}"
                for key, value in metrics.items()
                if key.endswith("accuracy")
            )
            logger.info(f"[node epoch {epoch:3d}] loss={loss.item():.4f} {summary}")

    if best_state is None:
        raise RuntimeError("No validation result was produced; check dataset masks.")
    model.load_state_dict(best_state)
    return best_epoch, best_metrics, best_state


def _build_neighbor_loader(data, args, *, input_nodes, training: bool):
    from torch_geometric.loader import NeighborLoader

    workers = int(args.num_workers)
    kwargs = {
        "data": data,
        "input_nodes": input_nodes,
        "num_neighbors": list(args.train_fanout if training else args.eval_fanout),
        "batch_size": int(args.batch_size if training else args.eval_batch_size),
        "shuffle": bool(training),
        "num_workers": workers,
        "pin_memory": True,
        "generator": torch.Generator().manual_seed(
            int(args.seed if training else args.eval_sampling_seed)
        ),
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
    return NeighborLoader(**kwargs)


def _amp_enabled(args, device: torch.device) -> bool:
    return bool(args.amp and device.type == "cuda")


def _forward_logits_and_features(model, x, edge_index):
    """Run hidden layers once and expose both pre-output features and logits."""
    features = model.forward_features(x, edge_index)
    logits = model.convs[-1](features, edge_index)
    return logits, features


@torch.no_grad()
def batched_node_inference(
    model, data, args, device: torch.device, *, input_nodes=None,
    return_features: bool = False,
):
    """Finite-fanout CPU stitching without a whole-graph GPU forward."""
    model.eval()
    predictions = torch.empty(int(data.num_nodes), dtype=torch.long, device="cpu")
    representation = None
    filled = torch.zeros(int(data.num_nodes), dtype=torch.bool, device="cpu")
    amp_enabled = _amp_enabled(args, device)
    cpu_rng_state = torch.random.get_rng_state()
    torch.manual_seed(int(args.eval_sampling_seed))
    try:
        loader = _build_neighbor_loader(
            data, args, input_nodes=input_nodes, training=False
        )
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            seed_count = int(batch.batch_size)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits, features = _forward_logits_and_features(
                    model, batch.x, batch.edge_index
                )
            node_ids = batch.n_id[:seed_count].cpu()
            if int(torch.unique(node_ids).numel()) != seed_count:
                raise RuntimeError("batched inference returned duplicate seed nodes in one batch")
            if bool(filled[node_ids].any()):
                raise RuntimeError("batched inference attempted to stitch a node more than once")
            predictions[node_ids] = logits[:seed_count].argmax(dim=1).cpu()
            if return_features:
                if representation is None:
                    representation = torch.empty(
                        (int(data.num_nodes), int(features.size(1))),
                        dtype=torch.float32,
                        device="cpu",
                    )
                representation[node_ids] = features[:seed_count].float().cpu()
            filled[node_ids] = True
            del batch, logits, features, node_ids
    finally:
        torch.random.set_rng_state(cpu_rng_state)
    if input_nodes is None:
        evaluated_ids = torch.arange(int(data.num_nodes), dtype=torch.long)
    else:
        requested = input_nodes.view(-1).cpu()
        evaluated_ids = (
            requested.nonzero(as_tuple=False).view(-1)
            if requested.dtype == torch.bool else requested.long()
        )
    if int(torch.unique(evaluated_ids).numel()) != int(evaluated_ids.numel()):
        raise RuntimeError("batched inference input_nodes contains duplicate node ids")
    missing = int((~filled[evaluated_ids]).sum())
    unexpected = int(filled.sum()) - int(evaluated_ids.numel())
    if missing or unexpected:
        raise RuntimeError(
            "batched inference stitching coverage mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )
    return predictions, representation, evaluated_ids


def _metrics_from_predictions(predictions, data, node_ids=None, splits=("train", "val", "test")):
    y = data.y.view(-1).cpu().numpy()
    pred = predictions.view(-1).cpu().numpy()
    if node_ids is None:
        node_ids_np = np.arange(len(y), dtype=np.int64)
    else:
        node_ids_np = node_ids.view(-1).cpu().numpy().astype(np.int64, copy=False)
    out = {}
    for split in splits:
        mask = getattr(data, f"{split}_mask", None)
        if mask is None or int(mask.sum()) == 0:
            continue
        selected = mask.view(-1).cpu().numpy()[node_ids_np].astype(bool)
        ids = node_ids_np[selected]
        if ids.size == 0:
            continue
        out[f"{split}_accuracy"] = float(accuracy_score(y[ids], pred[ids]))
        out[f"{split}_macro_f1"] = float(
            f1_score(y[ids], pred[ids], average="macro", zero_division=0)
        )
        out[f"{split}_micro_f1"] = float(
            f1_score(y[ids], pred[ids], average="micro", zero_division=0)
        )
    return out


def train_supervised_node_large(model, data, args, device, logger):
    """Neighbor-sampled supervised training with seed-row cross entropy."""
    model.to(device)
    loader = _build_neighbor_loader(
        data, args, input_nodes=data.train_mask, training=True
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    amp_enabled = _amp_enabled(args, device)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    best_val = -1.0
    best_epoch = -1
    best_state = None
    best_metrics = None
    logger.info(
        f"[large-train] NeighborLoader input_nodes=train_mask "
        f"batch_size={args.batch_size} fanout={args.train_fanout} "
        f"loss=seed_rows_only AMP={amp_enabled}"
    )

    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        seed_total = 0
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            seed_count = int(batch.batch_size)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(batch.x, batch.edge_index)[:seed_count]
                loss = F.cross_entropy(logits, batch.y.view(-1)[:seed_count])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu()) * seed_count
            seed_total += seed_count
            del batch, logits, loss

        should_evaluate = ((epoch + 1) % args.eval_every == 0) or epoch == args.epochs - 1
        metrics = None
        if should_evaluate:
            val_predictions, _, val_ids = batched_node_inference(
                model, data, args, device,
                input_nodes=data.val_mask, return_features=False,
            )
            metrics = _metrics_from_predictions(
                val_predictions, data, val_ids, splits=("val",)
            )
            val_acc = metrics.get("val_accuracy", -1.0)
            if val_acc > best_val:
                best_val = val_acc
                best_epoch = epoch
                best_metrics = metrics
                best_state = _cpu_state_dict(model)
        if epoch % args.log_every == 0 or epoch == args.epochs - 1 or should_evaluate:
            val_text = (
                f" val_accuracy={100 * metrics['val_accuracy']:.2f}"
                if metrics and "val_accuracy" in metrics else ""
            )
            logger.info(
                f"[large-node epoch {epoch:3d}] "
                f"seed_mean_loss={loss_sum / max(seed_total, 1):.4f}{val_text}"
            )

    if best_state is None:
        raise RuntimeError("No batched validation result was produced; check eval_every and masks")
    model.load_state_dict(best_state)
    model.to(device)
    return best_epoch, best_metrics, best_state


def evaluate_community_minibatch(
    representation: torch.Tensor, labels: torch.Tensor, num_classes: int, args
) -> dict:
    """Cluster CPU-stitched features without full-data ordinary KMeans."""
    from sklearn.cluster import MiniBatchKMeans
    from utils.metrics import evaluate_clustering

    features = representation.numpy()
    y = labels.view(-1).cpu().numpy()
    batch_size = max(int(args.kmeans_batch_size), int(num_classes))
    results = []
    for run in range(args.eval_runs):
        clusterer = MiniBatchKMeans(
            n_clusters=int(num_classes),
            batch_size=batch_size,
            n_init=int(args.kmeans_n_init),
            random_state=int(args.seed) + run,
        )
        for start in range(0, len(features), batch_size):
            clusterer.partial_fit(features[start:start + batch_size])
        pred = np.empty(len(features), dtype=np.int32)
        for start in range(0, len(features), batch_size):
            pred[start:start + batch_size] = clusterer.predict(
                features[start:start + batch_size]
            )
        results.append(evaluate_clustering(y, pred))
    return summarize(results)


def supervised_protocol_metadata(args, split_manifest: dict, *, large_graph: bool) -> dict:
    pre_output_width = (
        int(args.hidden_dim) * int(args.gat_heads)
        if args.encoder == "gat" and args.num_layers > 1
        else int(args.hidden_dim) if args.num_layers > 1 else "input_feature_width"
    )
    return {
        "name": (
            "supervised_neighbor_sampled_transductive"
            if large_graph else "supervised_full_batch_transductive"
        ),
        "training_path": "neighbor_sampled_large_graph" if large_graph else "full_batch",
        "graph_context": (
            "transductive full graph on CPU; labels/loss restricted to train seed nodes"
            if large_graph else "transductive full graph"
        ),
        "exact": not large_graph,
        "transductive_full_graph_context": True,
        "split": split_manifest,
        "model_seed": int(args.seed),
        "split_seed": int(args.split_seed),
        "sampler": ({
            "type": "PyG NeighborLoader",
            "input_nodes": "train_mask",
            "batch_size": int(args.batch_size),
            "num_neighbors": list(args.train_fanout),
            "num_workers": int(args.num_workers),
            "sampling_seed": int(args.seed),
        } if large_graph else None),
        "training_loss_scope": "sampled batch seed rows only" if large_graph else "all train_mask rows",
        "amp_requested": bool(args.amp and large_graph),
        "pre_output_feature_width": pre_output_width,
        "gat_heads": int(args.gat_heads) if args.encoder == "gat" else None,
        "gat_out_heads": int(args.gat_out_heads) if args.encoder == "gat" else None,
        "checkpoint_selection": "best_validation_accuracy",
        "inference": ({
            "type": "finite_fanout_neighbor_sampled_cpu_stitching",
            "batch_size": int(args.eval_batch_size),
            "num_neighbors": list(args.eval_fanout),
            "eval_sampling_seed": int(args.eval_sampling_seed),
            "deterministic_loader_generator": True,
            "whole_graph_gpu_forward": False,
            "cpu_stitching_validation": "every requested seed node written exactly once",
        } if large_graph else {
            "type": "exact_full_graph",
            "whole_graph_gpu_forward": True,
        }),
    }


def _canonical_undirected_edges(edge_index: torch.Tensor) -> np.ndarray:
    """Return sorted unique non-self-loop undirected pairs with shape ``[E, 2]``."""
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    pairs = set()
    for u, v in edge_index.detach().cpu().t().tolist():
        u, v = int(u), int(v)
        if u == v:
            continue
        pairs.add((u, v) if u < v else (v, u))
    if not pairs:
        raise ValueError("Link prediction requires at least one non-self-loop edge")
    return np.asarray(sorted(pairs), dtype=np.int64)


def _sample_unique_undirected_negatives(
    num_nodes: int,
    count: int,
    positive_set: set[tuple[int, int]],
    rng: np.random.RandomState,
) -> np.ndarray:
    """Sample unique canonical non-edges without touching any full-graph positive."""
    available = num_nodes * (num_nodes - 1) // 2 - len(positive_set)
    if count > available:
        raise ValueError(
            f"Cannot sample {count} unique negatives: graph has only {available} "
            "undirected non-edges"
        )
    negatives: set[tuple[int, int]] = set()
    while len(negatives) < count:
        batch = max(4 * (count - len(negatives)), 32)
        us = rng.randint(0, num_nodes, size=batch)
        vs = rng.randint(0, num_nodes, size=batch)
        for u, v in zip(us, vs):
            u, v = int(u), int(v)
            if u == v:
                continue
            pair = (u, v) if u < v else (v, u)
            if pair in positive_set or pair in negatives:
                continue
            negatives.add(pair)
            if len(negatives) == count:
                break
    return np.asarray(sorted(negatives), dtype=np.int64)


def _edge_tensor(pairs: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(pairs.T.copy(), dtype=torch.long)


def split_undirected_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
    train_frac: float,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Create a deterministic, leakage-free supervised link split.

    Positive edges are canonicalized before splitting.  The remainder after
    the requested train fraction is divided as evenly as possible between
    validation and test, both of which must be non-empty.  One globally unique
    negative is sampled per positive, with rejection against *all* positives.
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("link_train_frac must be strictly between 0 and 1")
    positives = _canonical_undirected_edges(edge_index)
    num_edges = len(positives)
    if num_edges < 3:
        raise ValueError(
            "Supervised link prediction requires at least three unique "
            "undirected non-self-loop edges for train/val/test"
        )

    rng = np.random.RandomState(seed)
    positives = positives[rng.permutation(num_edges)]
    num_train = min(max(int(np.floor(train_frac * num_edges)), 1), num_edges - 2)
    remaining = num_edges - num_train
    num_val = remaining // 2
    num_test = remaining - num_val

    train_pos = positives[:num_train]
    val_pos = positives[num_train:num_train + num_val]
    test_pos = positives[num_train + num_val:]
    full_positive_set = {tuple(pair) for pair in positives.tolist()}
    negatives = _sample_unique_undirected_negatives(
        num_nodes, num_edges, full_positive_set, rng
    )
    negatives = negatives[rng.permutation(num_edges)]
    train_neg = negatives[:num_train]
    val_neg = negatives[num_train:num_train + num_val]
    test_neg = negatives[num_train + num_val:]

    # Only train positives are made bidirectional for encoder propagation.
    train_pos_tensor = _edge_tensor(train_pos)
    train_edge_index = torch.cat(
        [train_pos_tensor, train_pos_tensor.flip(0)], dim=1
    )
    return {
        "train_pos": train_pos_tensor,
        "val_pos": _edge_tensor(val_pos),
        "test_pos": _edge_tensor(test_pos),
        "train_neg": _edge_tensor(train_neg),
        "val_neg": _edge_tensor(val_neg),
        "test_neg": _edge_tensor(test_neg),
        "train_edge_index": train_edge_index,
        "all_pos": _edge_tensor(positives),
    }


def _dot_logits(embedding: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    return (embedding[edge_index[0]] * embedding[edge_index[1]]).sum(dim=-1)


@torch.no_grad()
def evaluate_link_split(model, x, split, prefix: str) -> dict:
    """Evaluate one split using train-positive-only message propagation."""
    model.eval()
    embedding = model(x, split["train_edge_index"])
    pos = torch.sigmoid(_dot_logits(embedding, split[f"{prefix}_pos"]))
    neg = torch.sigmoid(_dot_logits(embedding, split[f"{prefix}_neg"]))
    return evaluate_link_scores(pos.cpu().numpy(), neg.cpu().numpy())


def train_supervised_link(data, args, device, run_dir, logger):
    """Train independent edge-reconstruction models and return aggregate stats."""
    if getattr(data, "split_edge", None) is not None:
        raise ValueError(
            "supervised_edge_reconstruction currently supports homogeneous "
            "edge_index graphs without an official split_edge object; OGB link "
            "datasets require a dataset-specific official-split protocol"
        )

    run_metrics = []
    best_epochs = []
    split_counts = []
    num_parameters = None
    for run in range(args.eval_runs):
        run_seed = args.seed + run
        set_seed(run_seed)
        split = split_undirected_edges(
            data.edge_index, int(data.num_nodes), args.link_train_frac, run_seed
        )
        split = {key: value.to(device) for key, value in split.items()}
        model = build_encoder(
            args.encoder,
            in_dim=data.num_features,
            hidden_dim=args.hidden_dim,
            out_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            gat_heads=args.gat_heads,
            gat_out_heads=args.gat_out_heads,
        ).to(device)
        num_parameters = sum(parameter.numel() for parameter in model.parameters())
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        best_val_auc = -1.0
        best_epoch = -1
        best_state = None
        best_val_metrics = None

        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            embedding = model(data.x, split["train_edge_index"])
            pos_logits = _dot_logits(embedding, split["train_pos"])
            neg_logits = _dot_logits(embedding, split["train_neg"])
            logits = torch.cat([pos_logits, neg_logits])
            labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()

            val_metrics = evaluate_link_split(model, data.x, split, "val")
            if val_metrics["auc"] > best_val_auc:
                best_val_auc = val_metrics["auc"]
                best_epoch = epoch
                best_val_metrics = val_metrics
                best_state = _cpu_state_dict(model)
            if epoch % args.log_every == 0 or epoch == args.epochs - 1:
                logger.info(
                    f"[link run {run + 1}/{args.eval_runs} epoch {epoch:3d}] "
                    f"loss={loss.item():.4f} val_auc={val_metrics['auc']:.4f} "
                    f"val_ap={val_metrics['ap']:.4f}"
                )

        if best_state is None:
            raise RuntimeError("No link-prediction validation result was produced")
        model.load_state_dict(best_state)
        test_metrics = evaluate_link_split(model, data.x, split, "test")
        run_result = {
            "val_auc": best_val_metrics["auc"],
            "val_ap": best_val_metrics["ap"],
            "test_auc": test_metrics["auc"],
            "test_ap": test_metrics["ap"],
        }
        run_metrics.append(run_result)
        best_epochs.append(best_epoch)
        split_counts.append({
            "train_positive": int(split["train_pos"].shape[1]),
            "validation_positive": int(split["val_pos"].shape[1]),
            "test_positive": int(split["test_pos"].shape[1]),
        })
        if not args.no_save_ckpt:
            save_checkpoint(
                {
                    "model": best_state,
                    "args": vars(args),
                    "task": "link_prediction",
                    "run": run,
                    "seed": run_seed,
                    "best_epoch": best_epoch,
                    "metrics": run_result,
                },
                os.path.join(run_dir, "ckpt", f"link_prediction_run_{run}_best.pt"),
            )
        logger.info(
            f"[link run {run + 1}/{args.eval_runs}] best_epoch={best_epoch} "
            f"test_auc={test_metrics['auc']:.4f} test_ap={test_metrics['ap']:.4f}"
        )

    return summarize(run_metrics), best_epochs, split_counts, num_parameters


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Supervised GCN/GAT node, community, and link baselines"
    )
    parser.add_argument("--dataset", default="ogbn_products")
    parser.add_argument("--encoder", choices=("gcn", "gat"), default="gat")
    parser.add_argument(
        "--tasks",
        default="node_classification,community_detection",
        help="comma-separated tasks: node_classification,community_detection,link_prediction",
    )
    parser.add_argument(
        "--task", choices=SUPPORTED_TASKS, default=None,
        help="legacy single-task override for --tasks",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--gat_heads", type=int, default=8)
    parser.add_argument("--gat_out_heads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-5)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--label_rate", type=float, default=0.1)
    parser.add_argument("--val_rate", type=float, default=0.1)
    parser.add_argument("--force_random_split", action="store_true")
    parser.add_argument(
        "--split_seed", type=int, default=42,
        help="node split seed, independent from the model/augmentation --seed",
    )
    parser.add_argument(
        "--split_manifest", default=None,
        help="reuse a prior split_manifest.json and its referenced split_indices.npz",
    )
    parser.add_argument("--link_train_frac", type=float, default=0.85)
    parser.add_argument("--eval_runs", type=int, default=3)
    parser.add_argument("--kmeans_n_init", type=int, default=10)
    parser.add_argument("--kmeans_batch_size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--out_dir", default="./outputs")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument(
        "--num_neighbors", default="15,10",
        help="NeighborLoader training fanout, e.g. 15,10",
    )
    parser.add_argument(
        "--eval_num_neighbors", default=None,
        help="finite-fanout batched inference; defaults to --num_neighbors",
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument(
        "--eval_sampling_seed", type=int, default=2027,
        help="fixed NeighborLoader sampling seed for repeatable validation/final inference",
    )
    parser.add_argument("--amp", action="store_true", help="CUDA automatic mixed precision")
    path_group = parser.add_mutually_exclusive_group()
    path_group.add_argument(
        "--large_graph", action="store_true",
        help="force NeighborLoader training/inference on a non-products dataset",
    )
    path_group.add_argument(
        "--full_batch", action="store_true",
        help="explicitly disable the products-default large-graph path",
    )
    parser.add_argument("--no_save_ckpt", action="store_true")
    return parser


def main():
    args = _build_parser().parse_args()
    tasks = parse_tasks(args.tasks, args.task)
    if args.eval_runs < 1:
        raise ValueError("eval_runs must be at least 1")
    for name in (
        "batch_size", "eval_batch_size", "eval_every", "gat_heads",
        "gat_out_heads", "kmeans_batch_size",
    ):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"{name} must be at least 1")
    if args.num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    if not 0.0 < args.label_rate < 1.0 or not 0.0 < args.val_rate < 1.0:
        raise ValueError("label_rate and val_rate must lie strictly between 0 and 1")
    if args.label_rate + args.val_rate >= 1.0:
        raise ValueError("label_rate + val_rate must be strictly less than 1")
    validate_task_configuration(tasks, args.num_layers)
    args.train_fanout = parse_fanout(args.num_neighbors, args.num_layers)
    args.eval_fanout = parse_fanout(
        args.eval_num_neighbors or args.num_neighbors, args.num_layers
    )
    large_graph = use_large_graph_path(args)
    if large_graph and any(value < 1 for value in args.train_fanout + args.eval_fanout):
        raise ValueError(
            "The scalable supervised path requires finite positive training and "
            "evaluation fanout; -1 all-neighbor expansion can OOM products."
        )
    if large_graph and "link_prediction" in tasks:
        raise ValueError(
            "The scalable supervised products lane currently supports only "
            "node_classification and community_detection; OGBL/link sampling "
            "is intentionally not implemented."
        )
    if args.split_manifest and args.force_random_split:
        raise ValueError("--split_manifest and --force_random_split are mutually exclusive")
    args.dataset = normalize_dataset_name(args.dataset)
    set_seed(args.seed)
    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    device = torch.device(dev)
    experiment = args.experiment or f"supervised_{args.encoder}_{args.dataset}"
    run_dir = os.path.join(args.out_dir, experiment)
    logger = get_logger(log_dir=run_dir)
    logger.info(
        f"args: {vars(args)} selected_tasks={tasks} large_graph={large_graph}"
    )

    data = load_dataset(args.dataset, args.data_root)
    if data.x is None:
        raise ValueError("Supervised GCN/GAT requires node features (data.x is None).")
    node_supervision_requested = bool(
        {"node_classification", "community_detection"}.intersection(tasks)
    )
    if node_supervision_requested:
        if getattr(data, "y", None) is None:
            raise ValueError("Node/community supervision requires node labels (data.y is None).")
        if args.split_manifest:
            data, loaded_manifest = load_split_manifest(
                data, args.split_manifest, args.dataset
            )
            args.split_seed = int(loaded_manifest["split_seed"])
            configured_rates = loaded_manifest.get("configured_rates", {})
            manifest_train_rate = float(
                configured_rates.get("train", loaded_manifest["actual_rates"]["train"])
            )
            manifest_val_rate = float(
                configured_rates.get("validation", loaded_manifest["actual_rates"]["val"])
            )
            split_manifest = save_split_manifest(
                data, run_dir, loaded_manifest["source"], args.split_seed,
                args.dataset, manifest_train_rate, manifest_val_rate,
            )
            split_manifest["reused_from"] = os.path.abspath(args.split_manifest)
            with open(os.path.join(run_dir, "split_manifest.json"), "w", encoding="utf-8") as handle:
                json.dump(split_manifest, handle, indent=2)
        else:
            had_complete_public_split = all(
                _has_split(data, split) for split in ("train", "val", "test")
            )
            data = ensure_splits(
                data,
                label_rate=args.label_rate,
                val_rate=args.val_rate,
                seed=args.split_seed,
                force_random=args.force_random_split,
            )
            if args.force_random_split or not had_complete_public_split:
                split_source = "random_global_unstratified"
            elif args.dataset == "ogbn_products":
                split_source = "official_ogb"
            else:
                split_source = "public_dataset"
            split_manifest = save_split_manifest(
                data, run_dir, split_source, args.split_seed, args.dataset,
                args.label_rate, args.val_rate,
            )
    else:
        split_manifest = None
    if not large_graph:
        data = data.to(device)
    logger.info(
        f"dataset={args.dataset} N={data.num_nodes} E={data.num_edges} "
        f"F={data.num_features} device={dev} "
        f"path={'neighbor_sampled' if large_graph else 'full_batch'}"
    )
    if split_manifest is not None:
        logger.info(
            f"split source={split_manifest['source']} seed={args.split_seed} "
            f"counts={split_manifest['counts']} hash={split_manifest['split_hash']}"
        )

    if node_supervision_requested:
        num_classes = int(data.y.max().item()) + 1
        model = build_encoder(
            args.encoder,
            in_dim=data.num_features,
            hidden_dim=args.hidden_dim,
            out_dim=num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout,
            gat_heads=args.gat_heads,
            gat_out_heads=args.gat_out_heads,
        ).to(device)
        n_params = sum(parameter.numel() for parameter in model.parameters())
        if large_graph:
            best_epoch, _, best_state = train_supervised_node_large(
                model, data, args, device, logger
            )
            final_predictions, representation, final_ids = batched_node_inference(
                model, data, args, device, input_nodes=None,
                return_features="community_detection" in tasks,
            )
            metrics = _metrics_from_predictions(
                final_predictions, data, final_ids
            )
        else:
            best_epoch, metrics, best_state = train_supervised_node(
                model, data, args, logger
            )
            representation = None
        protocol = supervised_protocol_metadata(
            args, split_manifest, large_graph=large_graph
        )

        if "node_classification" in tasks:
            stats = _as_summary(metrics)
            result = {
                "task": "node_classification",
                "dataset": args.dataset,
                "method": args.encoder,
                "protocol": protocol,
                "num_runs": 1,
                "best_epoch": best_epoch,
                "num_parameters": n_params,
                "stats": stats,
            }
            result_path = _write_result(run_dir, "node_classification", result)
            logger.info(f"saved node-classification results -> {result_path}")

        if not args.no_save_ckpt:
            save_checkpoint(
                {
                    "model": best_state,
                    "args": vars(args),
                    "task": "node_classification",
                    "best_epoch": best_epoch,
                    "stats": _as_summary(metrics),
                    "protocol": protocol,
                    "split_manifest": split_manifest,
                },
                os.path.join(run_dir, "ckpt", "node_classification_best.pt"),
            )

        if "community_detection" in tasks:
            if large_graph:
                if representation is None:
                    raise RuntimeError("Batched pre-output representation was not stitched")
                community_stats = evaluate_community_minibatch(
                    representation, data.y, num_classes, args
                )
                summary = "\n".join(
                    f"{key}={100 * value['mean']:.2f} +/- {100 * value['std']:.2f}"
                    for key, value in community_stats.items()
                )
                clustering = {
                    "algorithm": "MiniBatchKMeans",
                    "num_clusters": num_classes,
                    "batch_size": args.kmeans_batch_size,
                    "n_init": args.kmeans_n_init,
                }
            else:
                model.eval()
                with torch.no_grad():
                    representation = model.forward_features(data.x, data.edge_index)
                community_cfg = {
                    "seed": args.seed,
                    "eval_runs": args.eval_runs,
                    "kmeans_n_init": args.kmeans_n_init,
                    "eval_embedding": "z",
                }
                community_stats, summary = evaluate_community_detection(
                    representation, data, community_cfg
                )
                clustering = {
                    "algorithm": "kmeans",
                    "num_clusters": num_classes,
                    "n_init": args.kmeans_n_init,
                }
            result = {
                "task": "community_detection",
                "dataset": args.dataset,
                "method": args.encoder,
                "protocol": "supervised_node_classification_frozen_embedding",
                "num_runs": args.eval_runs,
                "source_checkpoint": "node_classification_best_validation_accuracy",
                "best_epoch": best_epoch,
                "labels_used": "train_mask",
                "evaluation_scope": "all_nodes",
                "representation": "pre_output_features",
                "clustering": clustering,
                "protocol_metadata": protocol,
                "num_parameters": n_params,
                "stats": community_stats,
            }
            result_path = _write_result(run_dir, "community_detection", result)
            logger.info(summary)
            logger.info(f"saved community-detection results -> {result_path}")

    if "link_prediction" in tasks:
        link_stats, best_epochs, split_counts, n_params = train_supervised_link(
            data, args, device, run_dir, logger
        )
        result = {
            "task": "link_prediction",
            "dataset": args.dataset,
            "method": args.encoder,
            "protocol": "supervised_edge_reconstruction",
            "num_runs": args.eval_runs,
            "decoder": "dot_product",
            "checkpoint_selection": "best_validation_auc",
            "edge_split": {
                "type": "deterministic_unique_undirected",
                "seed_per_run": "seed + run_index",
                "configured_train_fraction": args.link_train_frac,
                "remainder": "split_evenly_between_validation_and_test",
                "message_passing_edges": "train_positive_only_bidirectional",
                "negative_sampling": "unique_non_edges_rejected_against_all_full_graph_positives",
                "counts_per_run": split_counts,
            },
            "best_epochs": best_epochs,
            "num_parameters": n_params,
            "stats": link_stats,
        }
        result_path = _write_result(run_dir, "link_prediction", result)
        logger.info(f"saved link-prediction results -> {result_path}")


if __name__ == "__main__":
    main()
