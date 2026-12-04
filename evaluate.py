from __future__ import annotations

import argparse
import json
import os

import yaml

# from datasets.loader import load_dataset
# from main import DQGML
from tasks import (
    evaluate_node_classification,
    evaluate_link_prediction,
    evaluate_community_detection,
)
# from utils.checkpoint import load_model
# from utils.logger import get_logger
# from utils.seed import set_seed

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _parse_scalar(v):
    if v is None:
        return None
    lv = v.strip().lower()
    if lv in ("none", "null"):
        return None
    if lv in ("true", "false"):
        return lv == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def _set_nested(cfg, dotted_key, value):
    keys = dotted_key.split(".")
    d = cfg
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = _parse_scalar(value)


def load_config(path=None, overrides=None):
    if path is None:
        path = os.path.join(_ROOT, "config", "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for kv in overrides or []:
        if "=" not in kv:
            raise SystemExit(f"--cfg expects key=value, got {kv!r}")
        k, v = kv.split("=", 1)
        _set_nested(cfg, k.strip(), v)
    return cfg

TASK_FUNCS = {
    "node_classification": evaluate_node_classification,
    "link_prediction": evaluate_link_prediction,
    "community_detection": evaluate_community_detection,
}


def run_downstream(task, model, data, cfg, logger=None):
    task = task or cfg.get("task", "node_classification")
    if task not in TASK_FUNCS:
        raise ValueError(f"Unknown task {task!r}. Choose from {list(TASK_FUNCS)}")
    stats, txt = TASK_FUNCS[task](model, data, cfg)
    if logger:
        logger.info("\n" + txt)
    return task, stats, txt

def _save_results(cfg, task, stats, logger):
    out_dir = os.path.join(cfg.get("out_dir", "./outputs"), cfg.get("experiment", "gmcl"))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"results_{task}.json")
    with open(path, "w") as f:
        json.dump({"task": task, "dataset": cfg["dataset"], "stats": stats}, f, indent=2)
    if logger:
        logger.info(f"saved results -> {path}")


# def build_model_from_ckpt(cfg, ckpt_path, device):
#     model = DQGML(cfg)
#     model.to(device)
#     if ckpt_path and os.path.exists(ckpt_path):
#         load_model(model, ckpt_path, map_location=str(device))
#     return model


# def main():
#     p = argparse.ArgumentParser(description="GMCL evaluation")
#     p.add_argument("--config", default=None)
#     p.add_argument("--task", default=None, help="node_classification|link_prediction|community_detection")
#     p.add_argument("--dataset", default=None)
#     p.add_argument("--ckpt", default=None, help="path to a pretrained checkpoint")
#     p.add_argument("--device", default=None)
#     p.add_argument("--seed", type=int, default=None)
#     p.add_argument("--cfg", action="append", default=[], help="config overrides: key=value")
#     args = p.parse_args()

#     cfg = load_config(args.config, args.cfg)
#     if args.dataset:
#         cfg["dataset"] = args.dataset
#     if args.task:
#         cfg["task"] = args.task
#     if args.device:
#         cfg["device"] = args.device
#     if args.seed is not None:
#         cfg["seed"] = args.seed

#     set_seed(cfg["seed"])
#     out_dir = os.path.join(cfg.get("out_dir", "./outputs"), cfg.get("experiment", "gmcl"))
#     logger = get_logger(log_dir=out_dir)

#     import torch
#     dev = cfg.get("device", "cuda")
#     if dev == "cuda" and not torch.cuda.is_available():
#         dev = "cpu"
#     device = torch.device(dev)

#     data = load_dataset(cfg["dataset"], cfg.get("data_root", "./data"))
#     cfg["num_features"] = data.num_features
#     data = data.to(device)
#     logger.info(f"dataset={cfg['dataset']}  N={data.num_nodes}  E={data.num_edges}  "
#                 f"F={data.num_features}  classes={data.num_classes}")

#     ckpt = args.ckpt or os.path.join(out_dir, "ckpt", "best.pt")
#     model = build_model_from_ckpt(cfg, ckpt, device)
#     logger.info(f"loaded checkpoint: {ckpt}")

#     task, stats, txt = run_downstream(cfg.get("task"), model, data, cfg, logger)
#     print("\n" + txt)
#     _save_results(cfg, task, stats, logger)


# if __name__ == "__main__":
#     main()
