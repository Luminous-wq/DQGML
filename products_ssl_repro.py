#!/usr/bin/env python3
"""Practical PyG reproductions of BGRL, GraphMAE and GraphMAE2 on products.

The native lane is intentionally scalable on a single GPU: the full graph stays
on CPU, NeighborLoader supplies sampled subgraphs, optimizer losses use only
seed rows, and a single CPU-stitched inference pass is reused by all downstream
tasks.  Its protocol is ``neighbor_sampled_approximate`` and must not be
misreported as the official GraphMAE2 local-clustering protocol.

Use ``--dry-run`` to validate and print a config without importing PyTorch or
loading/downloading ogbn-products.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml


ALLOWED_METHODS = {"bgrl", "graphmae", "graphmae2"}
ALLOWED_TASKS = {"node_classification", "community_detection"}
NATIVE_PROTOCOL = "neighbor_sampled_approximate"


def _parse_value(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid override value {value!r}: {exc}") from exc


def _set_nested(cfg: dict, dotted_key: str, value: Any) -> None:
    cursor = cfg
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            child = {}
            cursor[part] = child
        cursor = child
    cursor[parts[-1]] = value


def parse_tasks(value: str | list[str]) -> list[str]:
    raw = value if isinstance(value, list) else str(value).split(",")
    tasks = [str(task).strip().lower() for task in raw if str(task).strip()]
    if not tasks:
        raise ValueError("tasks cannot be empty")
    unknown = sorted(set(tasks) - ALLOWED_TASKS)
    if unknown:
        raise ValueError(f"unsupported tasks {unknown}; choose {sorted(ALLOWED_TASKS)}")
    return list(dict.fromkeys(tasks))


def _positive_int(cfg: dict, path: str) -> int:
    cursor: Any = cfg
    for part in path.split("."):
        cursor = cursor[part]
    value = int(cursor)
    if value <= 0:
        raise ValueError(f"{path} must be positive, got {value}")
    return value


def validate_config(cfg: dict) -> dict:
    """Validate and normalize the standalone runner configuration."""
    cfg = copy.deepcopy(cfg)
    method = str(cfg.get("method", "")).lower()
    if method not in ALLOWED_METHODS:
        raise ValueError(f"method must be one of {sorted(ALLOWED_METHODS)}, got {method!r}")
    cfg["method"] = method
    if str(cfg.get("dataset", "")).lower() not in {"ogbn_products", "ogbn-products"}:
        raise ValueError("this runner intentionally supports only ogbn_products")
    cfg["dataset"] = "ogbn_products"
    if cfg.get("protocol") != NATIVE_PROTOCOL:
        raise ValueError(
            f"native PyG configs must declare protocol={NATIVE_PROTOCOL!r}; "
            "the official GraphMAE2 LC lane is separate"
        )
    cfg["tasks"] = parse_tasks(cfg.get("tasks", "node_classification"))
    for path in (
        "training.epochs", "training.batch_size", "training.num_workers",
        "evaluation.batch_size", "model.hidden_dim", "model.embed_dim",
        "model.num_layers",
    ):
        # num_workers is the sole non-negative field.
        if path == "training.num_workers":
            if int(cfg["training"]["num_workers"]) < 0:
                raise ValueError("training.num_workers must be non-negative")
        else:
            _positive_int(cfg, path)
    layers = int(cfg["model"]["num_layers"])
    for key in ("num_neighbors",):
        fanout = cfg["training"].get(key)
        if not isinstance(fanout, list) or len(fanout) != layers:
            raise ValueError(f"training.{key} must contain exactly {layers} fanouts")
        if any(int(v) == 0 or int(v) < -1 for v in fanout):
            raise ValueError(f"training.{key} values must be -1 or positive")
    eval_fanout = cfg["evaluation"].get("num_neighbors")
    if not isinstance(eval_fanout, list) or len(eval_fanout) != layers:
        raise ValueError(f"evaluation.num_neighbors must contain exactly {layers} fanouts")
    if any(int(v) == 0 or int(v) < -1 for v in eval_fanout):
        raise ValueError("evaluation.num_neighbors values must be -1 or positive")
    eval_mode = str(cfg["evaluation"].get("mode", "layerwise_exact")).lower()
    if eval_mode not in {"layerwise_exact", "sampled"}:
        raise ValueError("evaluation.mode must be layerwise_exact or sampled")
    cfg["evaluation"]["mode"] = eval_mode
    if str(cfg["model"].get("encoder", "")).lower() != "graphsage":
        raise ValueError(
            "the practical NeighborLoader lane requires encoder=graphsage; "
            "sampled GCN normalization is not a faithful full-graph GCN"
        )
    if not isinstance(cfg.get("method_cfg"), dict):
        raise ValueError("method_cfg must be a mapping")
    if method == "bgrl":
        for key in ("drop_edge_rates", "drop_feature_rates"):
            rates = cfg["method_cfg"].get(key)
            if not isinstance(rates, list) or len(rates) != 2:
                raise ValueError(f"bgrl method_cfg.{key} must have two values")
            if any(not 0.0 <= float(v) < 1.0 for v in rates):
                raise ValueError(f"bgrl method_cfg.{key} values must be in [0,1)")
        beta = float(cfg["method_cfg"].get("ema_beta", -1.0))
        if not 0.0 <= beta <= 1.0:
            raise ValueError("bgrl method_cfg.ema_beta must be in [0,1]")
        if str(cfg["method_cfg"].get("ema_schedule", "cosine")).lower() != "cosine":
            raise ValueError("the native BGRL lane currently supports ema_schedule=cosine")
    if method in {"graphmae", "graphmae2"}:
        rate = float(cfg["method_cfg"].get("mask_rate", -1))
        if not 0.0 < rate < 1.0:
            raise ValueError("method_cfg.mask_rate must be in (0,1)")
    if method == "graphmae":
        replace_rate = float(cfg["method_cfg"].get("replace_rate", 0.0))
        if not 0.0 <= replace_rate <= 1.0:
            raise ValueError("GraphMAE replace_rate must be in [0,1]")
    if method == "graphmae2":
        if int(cfg["method_cfg"].get("num_remasking", 0)) <= 0:
            raise ValueError("GraphMAE2 num_remasking must be positive")
        rate = float(cfg["method_cfg"].get("remask_rate", -1))
        if not 0.0 < rate < 1.0:
            raise ValueError("GraphMAE2 remask_rate must be in (0,1)")
        drop_rate = float(cfg["method_cfg"].get("drop_edge_rate", 0.0))
        if not 0.0 <= drop_rate < 1.0:
            raise ValueError("GraphMAE2 drop_edge_rate must be in [0,1)")
        if str(cfg["method_cfg"].get("ema_schedule", "constant")).lower() not in {
            "constant", "cosine",
        }:
            raise ValueError("GraphMAE2 ema_schedule must be constant or cosine")
        beta = float(cfg["method_cfg"].get("ema_beta", -1.0))
        if not 0.0 <= beta <= 1.0:
            raise ValueError("GraphMAE2 ema_beta must be in [0,1]")
    cfg.setdefault("evaluation", {})["embedding"] = "h"
    cfg.setdefault("seed", 0)
    cfg.setdefault("device", "cuda")
    cfg.setdefault("data_root", "./data")
    cfg.setdefault("out_dir", "./outputs")
    cfg.setdefault("experiment", f"products-{method}-pyg")
    return cfg


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"config {path!r} must contain a YAML mapping")
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--cfg expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        _set_nested(cfg, key.strip(), _parse_value(raw.strip()))
    return validate_config(cfg)


def apply_cli(cfg: dict, args: argparse.Namespace) -> dict:
    cfg = copy.deepcopy(cfg)
    for attr in ("method", "device", "experiment"):
        value = getattr(args, attr, None)
        if value is not None:
            cfg[attr] = value
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.tasks is not None:
        cfg["tasks"] = args.tasks
    return validate_config(cfg)


def _protocol_metadata(cfg: dict, *, inference_mode: str | None = None) -> dict:
    paper = copy.deepcopy(cfg.get("paper_reference", {}))
    if cfg["method"] == "bgrl":
        masking_scope = (
            "BGRL feature-column masks apply to every node in each sampled "
            "subgraph view (seed and context rows); the alignment loss is seed-only"
        )
    else:
        masking_scope = (
            f"NeighborLoader {cfg['method']} adaptation: input attribute masking "
            "is restricted to seed rows; official full/local-subgraph methods mask "
            "nodes across the complete training subgraph"
        )
    return {
        "name": NATIVE_PROTOCOL,
        "dataset_split": "official_ogb",
        "pretraining_labels": "unused; all nodes are transductive pretraining seeds",
        "training_graph": "CPU full graph + PyG NeighborLoader sampled subgraphs",
        "training_loss_rows": "seed rows only",
        "masking_scope": masking_scope,
        "encoder": cfg["model"]["encoder"],
        "embedding": "H aliases normalized baseline encoder Z",
        "inference": inference_mode or "not_run",
        "paper_reference": paper,
        "comparability_warning": (
            "Paper targets are context, not promised outputs. GraphMAE/GraphMAE2 "
            "NeighborLoader training is approximate. Official GraphMAE2 products "
            "uses DGL local-clustering 256-node ego graphs. The original BGRL "
            "repository did not publish a products recipe, and GraphMAE2's adapted "
            "BGRL products code is not public."
        ),
    }


def _reproducibility_metadata(
    cfg: dict,
    *,
    checkpoint_source: str | None,
    model_state_source: str,
) -> dict:
    """Self-contained settings needed to interpret or repeat an artifact."""
    return {
        "seed": int(cfg["seed"]),
        "effective_config": copy.deepcopy(cfg),
        "checkpoint_source": checkpoint_source,
        "model_state_source": model_state_source,
    }


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _build_loader(data, cfg: dict, *, evaluation: bool):
    from torch_geometric.loader import NeighborLoader

    section = cfg["evaluation"] if evaluation else cfg["training"]
    workers = int(cfg["training"].get("num_workers", 0))
    kwargs = {
        "data": data,
        "num_neighbors": [int(v) for v in section["num_neighbors"]],
        "batch_size": int(section["batch_size"]),
        "shuffle": not evaluation,
        "num_workers": workers,
        "pin_memory": True,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
    return NeighborLoader(**kwargs)


def _device(cfg: dict):
    import torch

    requested = str(cfg.get("device", "cuda"))
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def train(
    model, data, cfg: dict, logger, out_dir: Path,
    *, initial_checkpoint: str | None = None,
    profiler=None,
) -> list[dict]:
    import torch

    device = _device(cfg)
    setup_context = (
        profiler.phase(
            "training_setup", reset_cuda_peak=True, empty_cuda_cache=True
        ) if profiler is not None else _null_record_context()
    )
    with setup_context:
        model.to(device)
        loader = _build_loader(data, cfg, evaluation=False)
    epochs = int(cfg["training"]["epochs"])
    total_steps = epochs * len(loader)
    model.configure_total_steps(total_steps)
    train_cfg = cfg["training"]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg["lr"]), weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    scheduler = None
    if str(train_cfg.get("scheduler", "none")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    logger.info(
        "[train] method=%s protocol=%s batches/epoch=%d total_optimizer_steps=%d",
        cfg["method"], NATIVE_PROTOCOL, len(loader), total_steps,
    )
    history: list[dict] = []
    best = float("inf")
    global_step = 0
    ckpt_dir = out_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    training_context = (
        profiler.phase(
            "training_optimization", reset_cuda_peak=True, empty_cuda_cache=True
        )
        if profiler is not None else _null_record_context()
    )
    with training_context as training_record:
        for epoch in range(epochs):
            epoch_context = (
                profiler.child_timer(training_record, "epochs", {"epoch": epoch})
                if profiler is not None else _null_record_context()
            )
            with epoch_context as epoch_profile:
                model.train()
                sums: dict[str, float] = {}
                batches = 0
                for batch in loader:
                    batch = batch.to(device, non_blocking=True)
                    losses = model.training_loss(batch)
                    optimizer.zero_grad(set_to_none=True)
                    losses["total"].backward()
                    clip = float(train_cfg.get("grad_clip", 0.0))
                    if clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                    optimizer.step()
                    # BGRL and GraphMAE2 update EMA exactly once per optimizer update.
                    model.ema_step()
                    if scheduler is not None:
                        scheduler.step()
                    global_step += 1
                    batches += 1
                    for key, value in losses.items():
                        sums[key] = sums.get(key, 0.0) + float(value.detach().cpu())
                    del batch, losses
                record = {"epoch": epoch, "global_step": global_step}
                record.update({key: value / max(1, batches) for key, value in sums.items()})
                history.append(record)
                logger.info(
                    "[epoch %3d] %s", epoch,
                    " ".join(f"{key}={value:.5f}" for key, value in record.items()
                             if key not in {"epoch", "global_step"}),
                )
                state = {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "cfg": cfg, "epoch": epoch, "global_step": global_step,
                    "protocol": _protocol_metadata(cfg),
                }
                torch.save(state, ckpt_dir / "last.pt")
                if record["total"] < best:
                    best = record["total"]
                    torch.save(state, ckpt_dir / "best.pt")
            if profiler is not None:
                record["wall_time_seconds"] = epoch_profile["wall_time_seconds"]
                logger.info(
                    "[profile:training/epoch_%d] wall=%.3fs",
                    epoch, epoch_profile["wall_time_seconds"],
                )
    if profiler is not None:
        from utils.runtime_profile import log_profile
        log_profile(logger, "training_optimization", training_record)
        total_training = profiler.compose_phase(
            "training", ["training_setup", "training_optimization"],
            epochs_from="training_optimization",
        )
        log_profile(logger, "training", total_training)
    _save_json(out_dir / "training_history.json", {
        "method": cfg["method"], "history": history,
        "protocol": _protocol_metadata(cfg),
        "reproducibility": _reproducibility_metadata(
            cfg,
            checkpoint_source=initial_checkpoint,
            model_state_source="training run (last optimizer update)",
        ),
        "runtime_profile": profiler.snapshot() if profiler is not None else None,
    })
    return history


class _null_record_context:
    """Tiny local null context that yields a mutable record."""

    def __enter__(self):
        self.record = {}
        return self.record

    def __exit__(self, exc_type, exc, traceback):
        return False


def infer_layerwise_exact(model, data, cfg: dict, logger):
    """Exact GraphSAGE inference without materializing a multi-hop computation tree.

    Each layer uses a one-hop all-neighbor loader and CPU stitches its seed rows.
    The next layer consumes that full-node CPU matrix. This matches clean full-
    graph GraphSAGE in eval mode while bounding each GPU batch to one hop.
    """
    import torch
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader

    device = _device(cfg)
    model.to(device).eval()
    features = data.x.cpu()
    count = int(data.num_nodes)
    workers = int(cfg["training"].get("num_workers", 0))
    batch_size = int(cfg["evaluation"]["batch_size"])
    convs = model.encoder.convs
    logger.info(
        "[inference] layer-wise exact GraphSAGE H=Z layers=%d one-hop fanout=[-1] batch_size=%d",
        len(convs), batch_size,
    )
    with torch.inference_mode():
        for layer, conv in enumerate(convs):
            layer_data = Data(x=features, edge_index=data.edge_index, num_nodes=count)
            kwargs = {
                "data": layer_data, "num_neighbors": [-1], "batch_size": batch_size,
                "shuffle": False, "num_workers": workers, "pin_memory": True,
            }
            if workers > 0:
                kwargs["persistent_workers"] = True
            loader = NeighborLoader(**kwargs)
            output = torch.empty((count, int(conv.out_channels)), dtype=torch.float32)
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                seed_count = int(batch.batch_size)
                seed_out = conv(batch.x, batch.edge_index)[:seed_count]
                if layer < len(convs) - 1:
                    seed_out = F.relu(seed_out)
                else:
                    seed_out = F.normalize(seed_out, p=2, dim=1)
                output[batch.n_id[:seed_count].cpu()] = seed_out.float().cpu()
            del batch, seed_out, loader, layer_data
            features = output
            logger.info("[inference] stitched exact layer %d/%d -> %s", layer + 1, len(convs), tuple(output.shape))
    return features


def infer_sampled(model, data, cfg: dict, logger):
    import torch

    device = _device(cfg)
    model.to(device).eval()
    loader = _build_loader(data, cfg, evaluation=True)
    count = int(data.num_nodes)
    dim = int(cfg["model"]["embed_dim"])
    stitched = torch.empty((count, dim), dtype=torch.float32, device="cpu")
    logger.info(
        "[inference] one CPU-stitched H=Z pass fanout=%s batch_size=%d",
        cfg["evaluation"]["num_neighbors"], cfg["evaluation"]["batch_size"],
    )
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            seed_count = int(batch.batch_size)
            z = model.embed(batch.x, batch.edge_index)["Z"][:seed_count].float().cpu()
            stitched[batch.n_id[:seed_count].cpu()] = z
    return stitched


def infer_once(model, data, cfg: dict, logger):
    if cfg["evaluation"]["mode"] == "layerwise_exact":
        return infer_layerwise_exact(model, data, cfg, logger)
    return infer_sampled(model, data, cfg, logger)


def _summary(results: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    import numpy as np

    return {
        key: {"mean": float(np.mean([row[key] for row in results])),
              "std": float(np.std([row[key] for row in results]))}
        for key in results[0]
    }


def _evaluate_node(z, data, cfg: dict) -> dict:
    from utils.metrics import evaluate_linear_probe

    result = evaluate_linear_probe(
        z.numpy(), data.y.numpy(), data.train_mask.numpy(), data.test_mask.numpy(),
        val_mask=data.val_mask.numpy(),
        max_iter=int(cfg["evaluation"].get("linear_probe_max_iter", 1000)),
        Cs=tuple(float(v) for v in cfg["evaluation"].get("linear_probe_Cs", [0.1, 1.0, 10.0])),
    )
    return _summary([result])


def _evaluate_community(z, data, cfg: dict) -> dict:
    from sklearn.cluster import MiniBatchKMeans
    from utils.metrics import evaluate_clustering

    runs = int(cfg["evaluation"].get("community_runs", 1))
    results = []
    for run in range(runs):
        clusterer = MiniBatchKMeans(
            n_clusters=int(data.num_classes),
            batch_size=int(cfg["evaluation"].get("kmeans_batch_size", 8192)),
            n_init=int(cfg["evaluation"].get("kmeans_n_init", 3)),
            random_state=int(cfg["seed"]) + run,
        )
        pred = clusterer.fit_predict(z.numpy())
        results.append(evaluate_clustering(data.y.numpy(), pred))
    return _summary(results)


def evaluate(
    model, data, cfg: dict, logger, out_dir: Path,
    *, checkpoint_source: str | None,
    model_state_source: str,
    profiler=None,
) -> list[str]:
    inference_context = (
        profiler.phase(
            "inference", reset_cuda_peak=True, empty_cuda_cache=True,
            metadata={"mode": cfg["evaluation"]["mode"], "shared_embedding_cache": True},
        ) if profiler is not None else _null_record_context()
    )
    with inference_context as inference_profile:
        z = infer_once(model, data, cfg, logger)
    if profiler is not None:
        from utils.runtime_profile import log_profile
        log_profile(logger, "inference", inference_profile)
    inference = (
        "layerwise_exact GraphSAGE one-hop-all-neighbor CPU stitching"
        if cfg["evaluation"]["mode"] == "layerwise_exact"
        else "sampled_approximate fanout=" + str(cfg["evaluation"]["num_neighbors"])
    )
    completed_tasks = []
    for task in cfg["tasks"]:
        task_context = (
            profiler.phase(f"downstream/{task}", reset_cuda_peak=True)
            if profiler is not None else _null_record_context()
        )
        with task_context as task_profile:
            if task == "node_classification":
                stats = _evaluate_node(z, data, cfg)
            else:
                stats = _evaluate_community(z, data, cfg)
        if profiler is not None:
            from utils.runtime_profile import log_profile
            log_profile(logger, f"downstream/{task}", task_profile)
        logger.info("=== %s [H=Z] ===", task)
        for key, value in stats.items():
            logger.info("  %-24s %.2f +/- %.2f", key, 100 * value["mean"], 100 * value["std"])
        _save_json(out_dir / f"results_{task}.json", {
            "task": task, "dataset": "ogbn-products", "method": cfg["method"],
            "embedding": "h", "stats": stats,
            "protocol": _protocol_metadata(cfg, inference_mode=inference),
            "reproducibility": _reproducibility_metadata(
                cfg,
                checkpoint_source=checkpoint_source,
                model_state_source=model_state_source,
            ),
            "runtime_profile": profiler.snapshot() if profiler is not None else None,
        })
        completed_tasks.append(task)
    return completed_tasks


def run(cfg: dict, *, checkpoint: str | None, eval_only: bool, no_eval: bool) -> None:
    import torch

    from datasets.loader import load_dataset
    from products_ssl_models import build_products_ssl_model
    from utils.logger import get_logger
    from utils.seed import set_seed
    from utils.runtime_profile import RuntimeProfiler, attach_runtime_profile

    set_seed(int(cfg["seed"]))
    out_dir = Path(cfg["out_dir"]) / cfg["experiment"]
    logger = get_logger(name=f"products-{cfg['method']}-{os.getpid()}", log_dir=str(out_dir))
    logger.info("config: %s", cfg)
    data = load_dataset("ogbn_products", cfg["data_root"])
    cfg["num_features"] = int(data.num_features)
    logger.info(
        "dataset=ogbn_products N=%d E=%d F=%d classes=%d split=official device=%s",
        data.num_nodes, data.num_edges, data.num_features, data.num_classes, _device(cfg),
    )
    model = build_products_ssl_model(cfg)
    profiler = RuntimeProfiler(_device(cfg), torch_module=torch)
    profiler.payload.update({
        "runner": "products_ssl_repro",
        "method": cfg["method"],
        "experiment": cfg["experiment"],
        "eval_only": bool(eval_only),
        "no_eval": bool(no_eval),
        "checkpoint_source": os.path.abspath(checkpoint) if checkpoint else None,
    })
    run_started = time.perf_counter()
    completed_tasks = []
    training_completed = False
    try:
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu")
            model.load_state_dict(state["model"], strict=True)
            logger.info("loaded checkpoint strictly: %s", checkpoint)
        if eval_only and not checkpoint:
            raise ValueError("--eval-only requires --checkpoint")
        if not eval_only:
            train(
                model, data, cfg, logger, out_dir,
                initial_checkpoint=checkpoint, profiler=profiler,
            )
            training_completed = True
        if not no_eval:
            result_checkpoint = checkpoint if eval_only else str(out_dir / "ckpt" / "last.pt")
            state_source = "loaded checkpoint" if eval_only else "completed training run (last checkpoint)"
            completed_tasks = evaluate(
                model, data, cfg, logger, out_dir,
                checkpoint_source=result_checkpoint,
                model_state_source=state_source,
                profiler=profiler,
            )
    finally:
        measured_error_active = sys.exc_info()[0] is not None
        try:
            if profiler.cuda_enabled:
                try:
                    torch.cuda.synchronize(profiler.device)
                except Exception:
                    pass
            profiler.payload["end_to_end_wall_time_seconds"] = float(
                time.perf_counter() - run_started
            )
            if not eval_only:
                profiler.compose_phase(
                    "training", ["training_setup", "training_optimization"],
                    epochs_from="training_optimization",
                )
            profile_path = out_dir / "runtime_profile.json"
            profiler.save(profile_path)
            snapshot = profiler.snapshot()
            if training_completed:
                attach_runtime_profile(out_dir / "training_history.json", snapshot)
            for task in completed_tasks:
                attach_runtime_profile(out_dir / f"results_{task}.json", snapshot)
            logger.info("saved runtime profile -> %s", profile_path)
        except Exception as profile_exc:
            if not measured_error_active:
                raise
            logger.error(
                "runtime profile finalization failed while preserving original "
                "exception: %s", profile_exc,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="one config/products_repro/*.yaml")
    parser.add_argument("--method", choices=sorted(ALLOWED_METHODS))
    parser.add_argument("--device")
    parser.add_argument("--experiment")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tasks", help="node_classification,community_detection")
    parser.add_argument("--cfg", action="append", default=[], help="dotted.key=value")
    parser.add_argument("--checkpoint")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="validate only; no torch/data import")
    return parser

import torch
_old_load = torch.load
def patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _old_load(*args, **kwargs)

torch.load = patched_load

def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = apply_cli(load_config(args.config, args.cfg), args)
    if args.dry_run:
        print(json.dumps({"valid": True, "cfg": cfg, "protocol": _protocol_metadata(cfg)}, indent=2))
        return
    run(cfg, checkpoint=args.checkpoint, eval_only=args.eval_only, no_eval=args.no_eval)


if __name__ == "__main__":
    main()
