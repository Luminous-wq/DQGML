
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import warnings
from contextlib import nullcontext
import numpy as np
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import yaml
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from encoders import build_encoder  # noqa: E402
from datasets.loader import load_dataset  # noqa: E402
from evaluate import load_config, run_downstream, _save_results  # noqa: E402
from utils.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.seed import set_seed  # noqa: E402
from utils.minibatch import (  # noqa: E402
    use_minibatch, build_train_loader, build_eval_loader,
)
from tasks.eval_utils import get_embeddings  # noqa: E402
from tasks.node_classification import _get_masks  # noqa: E402
from utils.metrics import evaluate_linear_probe  # noqa: E402
from utils.runtime_profile import (  # noqa: E402
    RuntimeProfiler, attach_runtime_profile, log_profile,
)
from utils.task_config import resolve_task_list  # noqa: E402
from plat import plot_loss_and_acc
_EPS = 1e-12


def _normalized_mi_collapse_loss(assignments: torch.Tensor) -> torch.Tensor:
    """Return a normalized mutual-information anti-collapse loss.

    ``assignments`` contains per-node prototype probabilities with shape
    ``[batch_size, num_prototypes]``.  The objective is

        1 - (H(mean(P)) - mean(H(P_i))) / log(K),

    so balanced, confident use of all prototypes approaches zero, while both
    hard single-prototype collapse and identical uniform assignments approach
    one. Exact identical assignments are stationary points of mutual
    information, so this term amplifies existing between-node differences but
    cannot recover from perfectly symmetric collapse by itself. ``K <= 1`` has
    no meaningful diversity target and safely returns a graph-connected zero
    scalar.
    """
    if assignments.ndim != 2:
        raise ValueError(
            "prototype assignments must have shape [batch_size, num_prototypes]"
        )

    num_prototypes = assignments.size(1)
    if num_prototypes <= 1 or assignments.size(0) == 0:
        return assignments.sum() * 0.0

    per_node_entropy = -(
        assignments * assignments.clamp_min(_EPS).log()
    ).sum(dim=1)
    mean_assignment = assignments.mean(dim=0)
    marginal_entropy = -(
        mean_assignment * mean_assignment.clamp_min(_EPS).log()
    ).sum()

    # Keep both clamp bounds scalar for compatibility with older supported
    # PyTorch releases, whose overload resolution may reject Scalar/Tensor
    # mixtures for ``clamp``.
    log_k = math.log(num_prototypes)
    mutual_information = (
        marginal_entropy - per_node_entropy.mean()
    ).clamp(min=0.0, max=log_k)
    return 1.0 - mutual_information / log_k


@torch.no_grad()
def _sinkhorn_balanced_assignments(
    logits: torch.Tensor,
    epsilon: float,
    num_iters: int,
) -> torch.Tensor:
    """Return balanced per-sample targets using log-domain Sinkhorn.

    ``logits`` has shape ``[batch_size, num_prototypes]``.  The returned
    matrix has the same shape, rows sum to one, and prototype marginals are
    driven towards ``1 / K``.  Running entirely under ``no_grad`` makes this a
    stop-gradient target rather than an additional trainable loss branch.
    """
    if logits.ndim != 2:
        raise ValueError("Sinkhorn logits must have shape [batch_size, num_prototypes]")
    if logits.size(0) == 0:
        return logits.detach().clone()
    if logits.size(1) < 2:
        raise ValueError("Sinkhorn requires at least two prototypes")
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("sinkhorn_epsilon must be finite and > 0")
    if isinstance(num_iters, bool) or int(num_iters) != num_iters or num_iters < 1:
        raise ValueError("sinkhorn_iters must be an integer >= 1")

    # Work in float32 for fp16/bfloat16 stability and in log space to avoid
    # overflow from exp(logits / epsilon) at small epsilon.
    work_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    log_q = (logits.detach().to(work_dtype) / float(epsilon)).t()  # [K, B]
    log_q = log_q - torch.logsumexp(log_q.reshape(-1), dim=0)
    log_k = math.log(log_q.size(0))
    log_b = math.log(log_q.size(1))
    for _ in range(int(num_iters)):
        # Each prototype receives mass 1/K; each sample receives mass 1/B.
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True) - log_k
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) - log_b

    # The last column normalization gives columns of Q[K,B] mass 1/B.
    # Multiplying by B therefore makes each returned sample distribution sum 1.
    return (log_q + log_b).exp().t().to(dtype=logits.dtype)

_old_load = torch.load
def patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _old_load(*args, **kwargs)

torch.load = patched_load
def _parse_int_list(s):
    """Parse a CLI fanout spec: '[10,10]' / '10,10' / '10' -> [10, 10]."""
    if s is None:
        return None
    s = str(s).strip().strip("[]()")
    if not s:
        return None
    parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    return [int(p) for p in parts]


def _coerce_int_list(v):
    """Normalise a seed_offsets/num_neighbors value to a list[int] or None.

    Accepts a YAML list (``[0, 1, 2]``) or any CLI string form understood by
    :func:`_parse_int_list` (``"[0,1,2]"`` / ``"0,1,2"`` / ``"0"``)."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    return _parse_int_list(v)


def _parse_eval_embeddings(value) -> tuple[str, ...]:
    """Parse and de-duplicate checkpoint-evaluation embedding modes.

    Checkpoint-only evaluation intentionally supports only the two directly
    comparable DQ3 representations.  ``concat`` remains available to the
    internal inference cache but is not a reported downstream mode here.
    """
    if value is None:
        return ("z", "h")
    modes = []
    for raw in str(value).split(","):
        mode = raw.strip().lower()
        if not mode:
            continue
        if mode not in ("z", "h"):
            raise ValueError(
                f"--eval_embeddings accepts only z,h; got {mode!r}"
            )
        if mode not in modes:
            modes.append(mode)
    if not modes:
        raise ValueError("--eval_embeddings must contain at least one of z,h")
    return tuple(modes)


_CHECKPOINT_EVAL_TASKS = (
    "node_classification",
    "community_detection",
)

_TRAINING_TASKS = (
    "node_classification",
    "community_detection",
    "link_prediction",
)
_DEFAULT_TRAINING_TASKS = (
    "node_classification",
    "community_detection",
)


def _parse_checkpoint_eval_tasks(value) -> tuple[str, ...]:
    """Parse checkpoint-only downstream tasks in a stable, explicit order.

    Link prediction is deliberately excluded from this cached node-embedding
    protocol: it has separate edge-split and leakage requirements.  The two
    supported frozen-embedding tasks can safely reuse the same CPU Z/H cache.
    """
    return resolve_task_list(
        value,
        None,
        default=("node_classification",),
        supported=_CHECKPOINT_EVAL_TASKS,
        option_name="--eval_ckpt --tasks",
    )


def _parse_training_tasks(cli_value, config_value) -> tuple[str, ...]:
    """Resolve normal-training tasks with CLI > config > default precedence."""
    return resolve_task_list(
        cli_value,
        config_value,
        default=_DEFAULT_TRAINING_TASKS,
        supported=_TRAINING_TASKS,
        option_name="--tasks",
    )


_CHECKPOINT_EVAL_SAFE_PATHS = {
    "device",
    "data_root",
    "out_dir",
    "experiment",
    "dataset",
    "eval_runs",
    "force_random_split",
    "minibatch.eval_batch_size",
    "minibatch.eval_num_neighbors",
    "minibatch.num_workers",
}


def _cfg_override_keys(overrides) -> set[str]:
    keys = set()
    for item in overrides or ():
        key, sep, _ = str(item).partition("=")
        if not sep:
            continue  # load_config owns the user-facing syntax error.
        keys.add(key.strip())
    return keys


def _get_dotted(mapping: dict, path: str):
    value = mapping
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None, False
        value = value[part]
    return value, True


def _set_dotted_value(mapping: dict, path: str, value) -> None:
    parts = path.split(".")
    target = mapping
    for part in parts[:-1]:
        child = target.get(part)
        if not isinstance(child, dict):
            child = {}
            target[part] = child
        target = child
    target[parts[-1]] = copy.deepcopy(value)


def _restore_checkpoint_eval_config(
    checkpoint_cfg: dict,
    runtime_cfg: dict,
    selected_paths,
) -> dict:
    """Restore architecture from a checkpoint and merge safe eval settings.

    ``selected_paths`` contains only fields explicitly selected by the current
    config/CLI layer.  Training batch size and training fanout deliberately
    remain those saved in the checkpoint so mini-batch inference stays enabled
    and architecture/training semantics cannot be silently changed.
    """
    if not isinstance(checkpoint_cfg, dict) or not checkpoint_cfg:
        raise ValueError(
            "checkpoint is missing a non-empty state['cfg']; "
            "DQ3 checkpoint-only evaluation requires the saved training config"
        )
    if not isinstance(runtime_cfg, dict):
        raise ValueError("runtime evaluation config must be a mapping")

    selected = set(selected_paths or ())
    unsafe = selected - _CHECKPOINT_EVAL_SAFE_PATHS
    if unsafe:
        raise ValueError(
            "checkpoint-only evaluation may override only safe evaluation "
            f"fields; unsupported override(s): {sorted(unsafe)}"
        )

    restored = copy.deepcopy(checkpoint_cfg)
    checkpoint_dataset = restored.get("dataset")
    if not checkpoint_dataset:
        raise ValueError("checkpoint state['cfg'] does not identify its dataset")

    if "dataset" in selected:
        requested_dataset, present = _get_dotted(runtime_cfg, "dataset")
        if present and requested_dataset != checkpoint_dataset:
            raise ValueError(
                "checkpoint dataset mismatch: "
                f"checkpoint={checkpoint_dataset!r}, requested={requested_dataset!r}"
            )

    for path in selected - {"dataset"}:
        value, present = _get_dotted(runtime_cfg, path)
        if present:
            _set_dotted_value(restored, path, value)
    restored["dataset"] = checkpoint_dataset
    return restored


_EVAL_MODES_TO_KEYS = {
    "z": ("Z",),
    "h": ("H",),
    "concat": ("Z", "H"),
    "z_h": ("Z", "H"),
    "proto": ("Pc",),
    "proto_c": ("Pc",),
    "proto_s": ("Ps",),
    "proto_dual": ("Pc", "Ps"),
}


def _requested_eval_keys(cfg: dict | None) -> tuple[str, ...]:
    """Return only the full-node tensors required by ``eval_embedding``."""
    cfg = cfg or {}
    mode = str(cfg.get("eval_embedding", "z")).lower()
    try:
        return _EVAL_MODES_TO_KEYS[mode]
    except KeyError as exc:
        choices = "|".join(_EVAL_MODES_TO_KEYS)
        raise ValueError(
            f"eval_embedding={mode!r}; expected one of {choices}"
        ) from exc


def _expand_eval_fanout(value, num_layers: int) -> list[int]:
    """Local fanout normalisation used by the DQ2 large-graph safety path."""
    if isinstance(value, int):
        fanout = [int(value)]
    else:
        fanout = _coerce_int_list(value) or [10]
    if len(fanout) < num_layers:
        fanout += [fanout[-1]] * (num_layers - len(fanout))
    return fanout[:num_layers]


def _safe_eval_config(data, cfg: dict | None) -> tuple[dict, dict]:
    """Deep-copy cfg and make NeighborLoader evaluation safe on large graphs.

    Full-neighbour inference remains unchanged on small graphs.  Above
    ``minibatch.eval_full_neighbor_max_nodes`` (default 100k), an effective
    ``-1`` fanout is replaced by the finite training fanout.  This is sampled,
    approximate inference, and is reported as such in the returned metadata.
    """
    safe_cfg = copy.deepcopy(cfg or {})
    mb = safe_cfg.setdefault("minibatch", {})
    if not isinstance(mb, dict):
        mb = {}
        safe_cfg["minibatch"] = mb

    num_layers = max(int(safe_cfg.get("num_layers", 2)), 1)
    requested_fanout = _expand_eval_fanout(
        mb.get("eval_num_neighbors", [-1]), num_layers)
    requested_batch = int(mb.get("eval_batch_size", 4096))
    threshold = int(mb.get("eval_full_neighbor_max_nodes", 100_000))
    safe_batch_cap = max(int(mb.get("eval_safe_batch_size_cap", 2048)), 1)
    num_nodes = int(data.num_nodes)

    actual_fanout = list(requested_fanout)
    actual_batch = requested_batch
    safety_override = False
    warning_message = None
    if num_nodes > threshold:
        actual_batch = min(requested_batch, safe_batch_cap)
        safety_override = actual_batch != requested_batch
        if -1 in requested_fanout:
            training_fanout = _expand_eval_fanout(
                mb.get("num_neighbors", [15, 10, 5]), num_layers)
            conservative = [15, 10, 5]
            if len(conservative) < num_layers:
                conservative += [conservative[-1]] * (num_layers - len(conservative))
            conservative = conservative[:num_layers]
            actual_fanout = [
                (conservative[i] if training_fanout[i] == -1
                 else int(training_fanout[i]))
                if requested_fanout[i] == -1 else int(requested_fanout[i])
                for i in range(num_layers)
            ]
            safety_override = True
        if safety_override:
            warning_message = (
                "large-graph evaluation safety override: "
                f"num_nodes={num_nodes:,} exceeds "
                f"minibatch.eval_full_neighbor_max_nodes={threshold:,}; "
                f"eval_num_neighbors {requested_fanout} -> {actual_fanout}, "
                f"eval_batch_size {requested_batch} -> {actual_batch}. "
                "Evaluation uses sampled/approximate NeighborLoader inference, "
                "not exact full-neighbour inference."
            )

    mb["eval_num_neighbors"] = actual_fanout
    mb["eval_batch_size"] = actual_batch
    exact = all(hop == -1 for hop in actual_fanout)
    metadata = {
        "num_nodes": num_nodes,
        "requested_num_neighbors": requested_fanout,
        "actual_num_neighbors": actual_fanout,
        "requested_batch_size": requested_batch,
        "actual_batch_size": actual_batch,
        "full_neighbor_max_nodes": threshold,
        "safe_batch_size_cap": safe_batch_cap,
        "cpu_stitching": True,
        "inference": "exact_full_neighbor" if exact else "sampled_approximate",
        "safety_override": safety_override,
        "warning": warning_message,
    }
    return safe_cfg, metadata


class _CachedEmbeddingAdapter:
    """Expose one CPU embedding pass through both old and new evaluator APIs."""

    def __init__(self, output: dict, metadata: dict | None = None):
        self.output = output
        self.eval_metadata = copy.deepcopy(metadata or {})

    def eval(self):
        return self

    def embed(self, data):
        return self.output

    def embed_full_graph(self, data, cfg=None):
        return self.output


def _save_results_with_eval_metadata(cfg, task, stats, logger):
    """Save standard results, then persist DQ2 mini-batch inference metadata.

    ``evaluate._save_results`` intentionally owns the shared result schema.  DQ2
    adds this post-save field only when its cached mini-batch evaluation path
    populated ``cfg['evaluation_inference']``.
    """
    _save_results(cfg, task, stats, logger)
    path = os.path.join(
        cfg.get("out_dir", "./outputs"),
        cfg.get("experiment", "gmcl"),
        f"results_{task}.json",
    )
    metadata = cfg.get("evaluation_inference")
    runtime_profile = cfg.get("runtime_profile")
    if metadata or runtime_profile:
        with open(path) as f:
            payload = json.load(f)
        if metadata:
            payload["evaluation_inference"] = copy.deepcopy(metadata)
        if runtime_profile:
            payload["runtime_profile"] = copy.deepcopy(runtime_profile)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)


class HierarchicalAttention(nn.Module):
    """Two-stage softmax-gated fusion (non-residual; used by `coupled`)."""

    def __init__(self, d: int):
        super().__init__()
        self.score_c = nn.Linear(d, 1)
        self.score_s = nn.Linear(d, 1)
        self.score_z = nn.Linear(d, 1)
        self.score_r = nn.Linear(d, 1)

    @staticmethod
    def _gate(s1, s2):
        g = torch.softmax(torch.cat([s1, s2], dim=1), dim=1)
        return g[:, 0:1], g[:, 1:2]

    def forward(self, Z, Rc, Rs):
        g_c, g_s = self._gate(self.score_c(Rc), self.score_s(Rs))
        R = g_c * Rc + g_s * Rs
        g_z, g_r = self._gate(self.score_z(Z), self.score_r(R))
        return g_z * Z + g_r * R

    def gate_values(self, Z, Rc, Rs):
        """Memory-level gates (g_c, g_s), each [N,1], exposed for diagnostics."""
        return self._gate(self.score_c(Rc), self.score_s(Rs))


class ResidualFusion(nn.Module):
    """Residual memory enrichment: H = Z + g_c*proj(Rc) + g_s*proj(Rs)."""

    def __init__(self, d: int):
        super().__init__()
        self.gate = nn.Linear(d, 2)
        self.proj_c = nn.Linear(d, d)
        self.proj_s = nn.Linear(d, d)
        nn.init.zeros_(self.proj_c.weight); nn.init.zeros_(self.proj_c.bias)
        nn.init.zeros_(self.proj_s.weight); nn.init.zeros_(self.proj_s.bias)

    def forward(self, Z, Rc, Rs):
        residual_c, residual_s = self.residual_terms(Z, Rc, Rs)
        return Z + residual_c + residual_s

    def gate_values(self, Z, Rc, Rs):
        """(g_c, g_s), each [N,1], exposed for diagnostics."""
        g = torch.sigmoid(self.gate(Z))
        return g[:, 0:1], g[:, 1:2]

    def residual_terms(self, Z, Rc, Rs):
        """Return the two gated residual updates before they are added to Z."""
        g_c, g_s = self.gate_values(Z, Rc, Rs)
        return g_c * self.proj_c(Rc), g_s * self.proj_s(Rs)

    def contribution_ratios(self, Z, Rc, Rs):
        """Mean residual magnitudes relative to the mean base-latent magnitude."""
        residual_c, residual_s = self.residual_terms(Z, Rc, Rs)
        denom = Z.norm(dim=1).mean().clamp_min(torch.finfo(Z.dtype).eps)
        return (residual_c.norm(dim=1).mean() / denom,
                residual_s.norm(dim=1).mean() / denom)


class GMCL(nn.Module):
    """Joint BGRL and dual-bank balanced cross-view prototype learner."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        d = cfg["embed_dim"]
        self.tau = float(cfg.get("tau", 0.1))
        if not math.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and > 0")
        self.student_tau = float(cfg.get("student_tau", 0.2))
        if not math.isfinite(self.student_tau) or self.student_tau <= 0:
            raise ValueError("student_tau must be finite and > 0")
        self.sinkhorn_epsilon = float(cfg.get("sinkhorn_epsilon", 0.05))
        if not math.isfinite(self.sinkhorn_epsilon) or self.sinkhorn_epsilon <= 0:
            raise ValueError("sinkhorn_epsilon must be finite and > 0")
        raw_sinkhorn_iters = cfg.get("sinkhorn_iters", 3)
        if (isinstance(raw_sinkhorn_iters, bool)
                or not isinstance(raw_sinkhorn_iters, (int, np.integer))
                or int(raw_sinkhorn_iters) < 1):
            raise ValueError("sinkhorn_iters must be an integer >= 1")
        self.sinkhorn_iters = int(raw_sinkhorn_iters)
        self.lambda_proto = float(cfg.get("lambda_proto", 0.1))
        self.lambda_orth = float(cfg.get("lambda_orth", 0.0))  # cross-bank decorrelation (Mc vs Ms)
        # Weight for normalized MI anti-collapse loss (non-negative, about [0, 1]).
        self.lambda_balance = float(cfg.get("lambda_balance", 0.0))
        if not 0.0 <= self.lambda_balance <= 0.1:
            raise ValueError(
                "DQ3 lambda_balance now weights a normalized MI loss and must "
                "be in [0, 0.1]. Legacy configs commonly use 0.5 for the old "
                "negative-entropy loss; pass --lambda_balance 0.01 as the "
                "recommended starting value."
            )
        self.ema_beta = float(cfg.get("ema_beta", 0.99))

        # ---- fusion mode (inherited from gmcl2; orthogonal to re-mask) ----
        self.fusion = str(cfg.get("fusion", "dualhead")).lower()
        if self.fusion not in ("decoupled", "coupled", "residual", "dualhead"):
            raise ValueError(
                "fusion must be decoupled|coupled|residual|dualhead, "
                f"got {self.fusion!r}"
            )
        default_ah = {
            "decoupled": 0.0,
            "coupled": 1.0,
            "residual": 1.0,
            "dualhead": 0.5,
        }[self.fusion]
        self.lambda_ssl_h = float(cfg.get("lambda_ssl_h", default_ah))

        # ---- NEW: multi-view latent re-mask ----
        self.lambda_remask = float(cfg.get("lambda_remask", 1.0))
        self.remask_views = int(cfg.get("remask_views", 4))
        self.remask_rate = float(cfg.get("remask_rate", 0.3))
        if self.fusion == "residual":
            invalid = []
            if self.lambda_ssl_h != 1.0:
                invalid.append(f"lambda_ssl_h={self.lambda_ssl_h:g} (required 1)")
            for name, value in (
                ("lambda_remask", self.lambda_remask),
                ("lambda_orth", self.lambda_orth),
                ("lambda_balance", self.lambda_balance),
            ):
                if value != 0.0:
                    invalid.append(f"{name}={value:g} (required 0)")
            if invalid:
                raise ValueError(
                    "fusion=residual is the strict single-H-head objective "
                    "L_BGRL(H) + lambda_proto*L_Sinkhorn; " + "; ".join(invalid)
                )

        # ---- structural query Qs: decouple it from the content query Qc=Z ----
        #   content  : Qs = Anorm*Z                 (low-pass; baseline -> collapses with Qc)
        #   multihop : Qs = Anorm^k*Z  (k=struct_multihop)  (smoother -> still collapses)
        #   highpass : Qs = Z - Anorm*Z             (local deviation; moderate decoupling)
        #   role     : Qs = role_encoder(deg, pagerank [, +cc])  (pure topology -> full decoupling)
        self.struct_query = str(cfg.get("struct_query", "role")).lower()
        if self.struct_query not in ("content", "highpass", "multihop", "role"):
            raise ValueError(f"struct_query must be content|highpass|multihop|role, got {self.struct_query!r}")
        self.struct_multihop = int(cfg.get("struct_multihop", 2))
        self.struct_add_cc = bool(cfg.get("struct_add_cc", False))
        self._struct_cache = None
        if self.struct_query == "role":
            feat_dim = 2 + (1 if self.struct_add_cc else 0)   # [degree, pagerank] (+ clustering coef)
            self.role_encoder = nn.Sequential(
                nn.Linear(feat_dim, cfg["hidden_dim"]), nn.ReLU(inplace=True),
                nn.Linear(cfg["hidden_dim"], d),
            )

        # ---- feature-less graphs: learnable node Embedding (no one-hot-degree) ----
        self.featureless = bool(cfg.get("featureless", False))
        if self.featureless:
            self.node_emb_dim = int(cfg.get("node_emb_dim", 64))
            self.node_emb = nn.Embedding(int(cfg["num_nodes"]), self.node_emb_dim)
        else:
            self.node_emb_dim = None
            self.node_emb = None
        in_dim = self.node_emb_dim if self.featureless else cfg["num_features"]

        # ---- encoder + EMA target encoder ----
        self.encoder = build_encoder(
            cfg["encoder"], in_dim=in_dim, hidden_dim=cfg["hidden_dim"],
            out_dim=d, num_layers=cfg["num_layers"], dropout=cfg["dropout"],
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # ---- two prototype memories (global prototype clustering) ----
        prototype_num = int(cfg.get("prototype_num", 64))
        if prototype_num < 2:
            raise ValueError("prototype_num must be >= 2")
        self.Mc = nn.Parameter(F.normalize(torch.randn(prototype_num, d), dim=1))
        self.Ms = nn.Parameter(F.normalize(torch.randn(prototype_num, d), dim=1))
        self.register_buffer("target_Mc", self.Mc.detach().clone())
        self.register_buffer("target_Ms", self.Ms.detach().clone())

        # ---- fusion + online predictor(s) ----
        self.fuse = (ResidualFusion(d)
                     if self.fusion in ("residual", "dualhead")
                     else HierarchicalAttention(d))
        self.target_fuse = copy.deepcopy(self.fuse)
        for p in self.target_fuse.parameters():
            p.requires_grad_(False)
        # A true single-H-head residual/coupled run does not allocate an unused
        # Z predictor.  Re-mask still needs it when explicitly enabled.
        if self.fusion in ("decoupled", "dualhead") or self.lambda_remask > 0:
            self.predictor_z = nn.Sequential(
                nn.Linear(d, 2 * d), nn.ReLU(inplace=True), nn.Linear(2 * d, d))
        if self.fusion != "decoupled":
            self.predictor_h = nn.Sequential(
                nn.Linear(d, 2 * d), nn.ReLU(inplace=True), nn.Linear(2 * d, d))

        aug = cfg.get("augment", {}) or {}
        aug_b = aug.get("view_b", {}) or {}
        self._aug_a = self._aug_cfg(aug)
        self._aug_b = self._aug_cfg(aug_b) if aug_b else dict(self._aug_a)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _aug_cfg(d):
        return dict(
            node_mask_rate=d.get("node_mask_rate", 0.0),
            edge_drop_rate=d.get("edge_drop_rate", 0.0),
            feature_mask_rate=d.get("feature_mask_rate", 0.0),
        )

    @staticmethod
    def _augment_view(data, node_mask_rate, edge_drop_rate, feature_mask_rate,
                      batch_size=None):
        """Augment a (sub)graph view. When ``batch_size`` is given (NeighborLoader
        mini-batch), node/feature masking is restricted to the SEED rows
        ``x[:batch_size]`` so neighbour nodes used only for message passing keep
        clean features. Edge drop is applied to the whole sampled subgraph."""
        x = data.x.clone()
        edge_index = data.edge_index.clone()
        N, Fd = x.shape
        dev = x.device
        n_aug = batch_size if batch_size is not None else N   # only perturb seeds in minibatch
        if node_mask_rate > 0:
            k = int(node_mask_rate * n_aug)
            if k > 0:
                x[torch.randperm(n_aug, device=dev)[:k]] = 0.0
        if feature_mask_rate > 0:
            k = int(feature_mask_rate * Fd)
            if k > 0:
                cols = torch.randperm(Fd, device=dev)[:k]
                if batch_size is not None:
                    x[:batch_size, cols] = 0.0
                else:
                    x[:, cols] = 0.0
        if edge_drop_rate > 0:
            E = edge_index.size(1)
            keep = torch.rand(E, device=dev) > edge_drop_rate
            if int(keep.sum()) == 0:
                keep[torch.randint(0, E, (1,), device=dev)] = True
            edge_index = edge_index[:, keep]
        out = data.clone()
        out.x, out.edge_index = x, edge_index
        return out

    @staticmethod
    def _norm_adj(edge_index, num_nodes):
        from torch_geometric.utils import add_self_loops, degree
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        row, col = edge_index[0], edge_index[1]
        d_inv = degree(col, num_nodes=num_nodes, dtype=torch.float).pow(-0.5)
        d_inv[torch.isinf(d_inv)] = 0.0
        return torch.sparse_coo_tensor(
            edge_index, d_inv[row] * d_inv[col], (num_nodes, num_nodes)
        ).coalesce()

    def _retrieve(self, Q, M):
        Mn = F.normalize(M, dim=1)
        P = ((Q @ Mn.t()) / self.tau).softmax(dim=1)
        return P, P @ Mn

    # -- structural query Qs (controls how the structural bank Ms is queried) -- #
    def _struct_query(self, Z, edge_index, num_nodes, n_id=None):
        """Build the structural query Qs. Propagation modes use the (possibly
        augmented) view adjacency; `role` is a learned map of cached full-graph
        topology features and is therefore view-invariant (and content-free).

        In NeighborLoader mini-batches ``n_id`` carries the global node ids of
        the sampled subgraph; for `role` the full-graph cache is indexed by it."""
        if self.struct_query == "role":
            if self._struct_cache is None:
                raise RuntimeError(
                    "role-mode structural cache not built; call "
                    "model.prepare_full_struct_cache(full_data, device) first.")
            feats = self._struct_cache[n_id] if n_id is not None else self._struct_cache
            return F.normalize(self.role_encoder(feats), dim=1)
        Anorm = self._norm_adj(edge_index, num_nodes)
        if self.struct_query == "multihop":
            low = Z
            for _ in range(self.struct_multihop):
                low = torch.sparse.mm(Anorm, low)
            return F.normalize(low, dim=1)
        if self.struct_query == "highpass":
            return F.normalize(Z - torch.sparse.mm(Anorm, Z), dim=1)
        return F.normalize(torch.sparse.mm(Anorm, Z), dim=1)        # content (low-pass)

    def _ensure_struct_features(self, edge_index, num_nodes, device):
        """Compute + cache full-graph structural features [N, feat_dim]
        (log-degree, pagerank, optional clustering coef). Computed once on the
        full graph, reused for every view/augmentation."""
        cache = self._struct_cache
        if cache is not None and cache.shape[0] == num_nodes and cache.device == device:
            return
        from torch_geometric.utils import degree
        dev = edge_index.device
        deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.float)
        feats = [torch.log1p(deg).view(-1, 1),
                 self._pagerank(edge_index, num_nodes).view(-1, 1)]
        if self.struct_add_cc:
            feats.append(self._clustering_coeff(edge_index, num_nodes).view(-1, 1))
        Fm = torch.cat(feats, dim=1).to(dev)
        Fm = (Fm - Fm.mean(0)) / (Fm.std(0) + 1e-6)               # per-feature standardise
        self._struct_cache = Fm

    @torch.no_grad()
    def prepare_full_struct_cache(self, data, device):
        """Precompute the role-mode structural cache on the FULL graph once and
        pin it to ``device``. Required for NeighborLoader role mode: each batch
        indexes this cache by global node id (``batch.n_id``). No-op for other
        struct_query modes."""
        if self.struct_query != "role":
            return
        if self.struct_add_cc and data.num_nodes > 100_000:
            raise ValueError(
                "struct_add_cc (NetworkX clustering coefficient) is infeasible on "
                "large graphs; set struct_add_cc=false for mini-batch / role mode.")
        self._ensure_struct_features(data.edge_index, data.num_nodes, data.edge_index.device)
        self._struct_cache = self._struct_cache.to(device)

    def _pagerank(self, edge_index, num_nodes, alpha=0.85, iters=200, tol=1e-6):
        """PageRank centrality via power iteration on the row-stochastic transition."""
        from torch_geometric.utils import degree
        dev = edge_index.device
        row = edge_index[0]
        deg = degree(row, num_nodes=num_nodes, dtype=torch.float).clamp_min(1.0)
        P = torch.sparse_coo_tensor(edge_index, 1.0 / deg[row], (num_nodes, num_nodes)).coalesce()
        pr = torch.full((num_nodes,), 1.0 / num_nodes, device=dev)
        teleport = (1.0 - alpha) / num_nodes
        for _ in range(iters):
            pr_new = alpha * (P.t() @ pr) + teleport
            if (pr_new - pr).abs().max() < tol:
                pr = pr_new
                break
            pr = pr_new
        return pr

    def _clustering_coeff(self, edge_index, num_nodes):
        """Local clustering coefficient via NetworkX (small graphs only)."""
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(zip(edge_index[0].cpu().tolist(), edge_index[1].cpu().tolist()))
        return torch.tensor([nx.clustering(G, i) for i in range(num_nodes)],
                            dtype=torch.float, device=edge_index.device)

    @staticmethod
    def _latent_remask(Z, rate):
        """Zero out a random `rate` fraction of latent channels (same mask across
        all nodes within one view -> structured channel masking, like GraphMAE2
        latent re-mask). Different draw each call -> multi-view diversity."""
        if rate <= 0:
            return Z
        d = Z.size(1)
        k = int(rate * d)
        if k <= 0 or k >= d:
            return Z
        mask = torch.ones(d, device=Z.device)
        mask[torch.randperm(d, device=Z.device)[:k]] = 0.0
        return Z * mask.unsqueeze(0)

    @torch.no_grad()
    def ema_step(self, beta: float):
        if not math.isfinite(float(beta)) or not 0.0 <= beta <= 1.0:
            raise ValueError("EMA beta must be finite and in [0, 1]")
        for o, t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            t.mul_(beta).add_(o.detach(), alpha=1.0 - beta)
        for o, t in zip(self.fuse.parameters(), self.target_fuse.parameters()):
            t.mul_(beta).add_(o.detach(), alpha=1.0 - beta)
        self.target_Mc.mul_(beta).add_(self.Mc.detach(), alpha=1.0 - beta)
        self.target_Ms.mul_(beta).add_(self.Ms.detach(), alpha=1.0 - beta)

    @torch.no_grad()
    def _sync_target_banks(self):
        self.target_Mc.copy_(self.Mc)
        self.target_Ms.copy_(self.Ms)

    @torch.no_grad()
    def warm_start(self, data, n_iters: int = 100):
        """KMeans warm start: Mc on Z, Ms on the structural query Ms retrieves with."""
        from sklearn.cluster import KMeans
        if str(self.cfg.get("prototype_init", "random")).lower() != "kmeans":
            self._sync_target_banks()
            return
        self.eval()
        device = next(self.parameters()).device
        if hasattr(data, 'x') and data.x.device != device:
            data = data.to(device)
        if hasattr(data, 'edge_index') and data.edge_index.device != device:
            data.edge_index = data.edge_index.to(device)

        Z = F.normalize(self.encoder(self._features(data), data.edge_index), dim=1)
        if self.struct_query == "role":
            self._ensure_struct_features(data.edge_index, Z.size(0), Z.device)
        Qs = self._struct_query(Z, data.edge_index, Z.size(0), None)
        for M, Q in ((self.Mc, Z), (self.Ms, Qs)):
            feats = Q.detach().cpu().numpy()
            k = min(M.size(0), feats.shape[0])
            km = KMeans(n_clusters=k, n_init=min(n_iters, 10), random_state=0).fit(feats)
            c = torch.as_tensor(km.cluster_centers_, dtype=M.dtype, device=M.device)
            if c.shape[0] < M.size(0):
                c = c.repeat((M.size(0) + c.shape[0] - 1) // c.shape[0], 1)[: M.size(0)]
            M.copy_(F.normalize(c, dim=1))
        self._sync_target_banks()

    # ------------------------------------------------------------------ #
    def _features(self, data):
        """Node feature matrix for this (sub)graph. Feature-less datasets index
        the learnable embedding by global node id (``data.n_id`` in mini-batches,
        ``arange(N)`` in full-graph); otherwise ``data.x``."""
        if self.node_emb is None:
            return data.x
        n_id = getattr(data, "n_id", None)
        if n_id is None:
            n_id = torch.arange(data.num_nodes, device=self.node_emb.weight.device)
        return self.node_emb(n_id)

    def _represent(self, data) -> dict:
        Z = F.normalize(self.encoder(self._features(data), data.edge_index), dim=1)
        Pc, Rc = self._retrieve(Z, self.Mc)
        n_id = getattr(data, "n_id", None)
        if self.struct_query == "role" and n_id is None:
            self._ensure_struct_features(data.edge_index, Z.size(0), Z.device)
        Zs = self._struct_query(Z, data.edge_index, Z.size(0), n_id=n_id)
        Ps, Rs = self._retrieve(Zs, self.Ms)
        H = self.fuse(Z, Rc, Rs)
        return {"Z": Z, "H": H, "Rc": Rc, "Rs": Rs, "Pc": Pc, "Ps": Ps,
                "Mc": self.Mc, "Ms": self.Ms}

    def forward(self, data, augment: bool = True, is_minibatch: bool = False) -> dict:
        if not augment:
            return self._represent(data)

        # materialise low-dim features from the learnable embedding if featureless
        if self.node_emb is not None:
            data = data.clone()
            data.x = self._features(data)

        bs = int(getattr(data, "batch_size", 0)) or None     # seed count (minibatch)
        bs_arg = bs if is_minibatch else None
        GA = self._augment_view(data, **self._aug_a, batch_size=bs_arg)
        GB = self._augment_view(data, **self._aug_b, batch_size=bs_arg)

        n_id = getattr(data, "n_id", None)
        if self.struct_query == "role" and n_id is None:
            self._ensure_struct_features(data.edge_index, data.x.size(0), data.x.device)
        ZA = F.normalize(self.encoder(GA.x, GA.edge_index), dim=1)
        PcA, RcA = self._retrieve(ZA, self.Mc)
        ZsA = self._struct_query(ZA, GA.edge_index, ZA.size(0), n_id=n_id)
        PsA, RsA = self._retrieve(ZsA, self.Ms)

        with torch.no_grad():
            ZB = F.normalize(self.target_encoder(GB.x, GB.edge_index), dim=1)
            PcB, RcB = self._retrieve(ZB, self.target_Mc)
            ZsB = self._struct_query(ZB, GB.edge_index, ZB.size(0), n_id=n_id)
            PsB, RsB = self._retrieve(ZsB, self.target_Ms)

        g_c, g_s = self.fuse.gate_values(ZA, RcA, RsA)   # memory gates for diagnostics
        out = {"Pc_a": PcA, "Pc_b": PcB, "Ps_a": PsA, "Ps_b": PsB,
               "tgt_z": ZB, "g_c": g_c, "g_s": g_s,
               "Qc": ZA, "Qs": ZsA, "Qc_b": ZB, "Qs_b": ZsB,
               "Rc_a": RcA, "Rs_a": RsA}

        # main BGRL head(s) on the CLEAN online latent
        if self.fusion == "decoupled":
            out["pred_z"] = self.predictor_z(ZA)
        elif self.fusion in ("coupled", "residual"):
            out["pred_h"] = self.predictor_h(self.fuse(ZA, RcA, RsA))
            out["tgt_h"] = self.target_fuse(ZB, RcB, RsB)
        else:  # dualhead
            out["pred_z"] = self.predictor_z(ZA)
            out["pred_h"] = self.predictor_h(self.fuse(ZA, RcA, RsA))
            out["tgt_h"] = self.target_fuse(ZB, RcB, RsB)

        # ---- NEW: multi-view latent re-mask -> align each corrupted view to ZB ----
        if self.lambda_remask > 0 and self.remask_views > 0:
            out["pred_remask"] = [
                self.predictor_z(self._latent_remask(ZA, self.remask_rate))
                for _ in range(self.remask_views)
            ]
        if bs is not None:
            out["batch_size"] = bs        # consumed by compute_loss / diagnostics
        return out

    @torch.no_grad()
    def embed(self, data) -> dict:
        # Compatibility with evaluators that still call model.embed(data): in
        # mini-batch mode this dispatch must happen before any whole-graph .to().
        if use_minibatch(self.cfg):
            return self.embed_full_graph(data, self.cfg)
        self.eval()
        device = next(self.parameters()).device
        if hasattr(data, 'x') and data.x.device != device:
            data = data.to(device)
        if hasattr(data, 'edge_index') and data.edge_index.device != device:
            data.edge_index = data.edge_index.to(device)
        return self._represent(data)

    @torch.no_grad()
    def embed_full_graph(self, data, cfg: dict | None = None) -> dict:
        """Full-graph [N, d] inference via NeighborLoader (stitching seed outputs).

        The graph and stitched result buffers stay on CPU.  Only each sampled
        subgraph is moved to the model device, and only its seed rows are copied
        back.  Node-sized buffers are allocated only for the configured
        ``eval_embedding`` mode.
        """
        self.eval()
        cfg = self.cfg if cfg is None else cfg
        full_data = data.cpu()
        safe_cfg, metadata = _safe_eval_config(full_data, cfg)
        metadata["requested_keys"] = list(_requested_eval_keys(safe_cfg))
        self._last_eval_metadata = metadata
        signature = (
            tuple(metadata["actual_num_neighbors"]),
            metadata["actual_batch_size"],
            tuple(_requested_eval_keys(safe_cfg)),
        )
        message = metadata.get("warning")
        logger = getattr(self, "_eval_logger", None)
        if message and getattr(self, "_last_eval_warning_signature", None) != signature:
            if logger is not None:
                logger.warning(message)
            else:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            self._last_eval_warning_signature = signature
        if getattr(self, "_last_eval_log_signature", None) != signature:
            info = (
                "  [eval-inference] "
                f"fanout={metadata['actual_num_neighbors']} "
                f"batch_size={metadata['actual_batch_size']} "
                f"mode={metadata['inference']} CPU_stitching=True "
                f"keys={list(_requested_eval_keys(safe_cfg))}"
            )
            if logger is not None:
                logger.info(info)
            self._last_eval_log_signature = signature

        N = full_data.num_nodes
        d = self.cfg["embed_dim"]
        K = self.Mc.size(0)
        dev = next(self.parameters()).device
        keys = _requested_eval_keys(safe_cfg)
        widths = {"Z": d, "H": d, "Pc": K, "Ps": K}
        output = {
            key: torch.zeros(N, widths[key], dtype=torch.float32, device="cpu")
            for key in keys
        }
        output["Mc"] = self.Mc.detach().cpu()
        output["Ms"] = self.Ms.detach().cpu()

        if self.struct_query == "role":
            cache = self._struct_cache
            if (cache is None or cache.shape[0] != N or cache.device != dev):
                self.prepare_full_struct_cache(full_data, dev)

        loader = build_eval_loader(full_data, safe_cfg)
        for batch in loader:
            batch = batch.to(dev)
            bs = int(batch.batch_size)
            seed_ids = batch.n_id[:bs].detach().cpu()
            rep = self._represent(batch)
            for key in keys:
                output[key][seed_ids] = rep[key][:bs].detach().to("cpu")
            del rep, batch, seed_ids
        return output

    # ------------------------------------------------------------------ #
    @staticmethod
    def _bgrl(pred, tgt):
        if pred is None or tgt is None:
            return None
        cos = (F.normalize(pred, dim=1) * F.normalize(tgt, dim=1)).sum(dim=1)
        return 2.0 - 2.0 * cos.mean()

    @staticmethod
    def _ce(p_pred, p_target):
        return -(p_target * (p_pred + _EPS).log()).sum(dim=1).mean()

    @staticmethod
    def _seed_slice(t, bs):
        """Restrict a per-node tensor to the seed rows in mini-batch mode."""
        if t is None or bs is None:
            return t
        return t[:bs]

    # def compute_loss(self, out: dict) -> dict:
    #     bs = out.get("batch_size")                         # None -> full graph
    #     s = lambda t: self._seed_slice(t, bs)
    #     zero = out["Pc_a"].new_zeros(())
    #     l_z = self._bgrl(s(out.get("pred_z")), s(out.get("tgt_z")))
    #     l_h = self._bgrl(s(out.get("pred_h")), s(out.get("tgt_h")))
    #     l_ssl_z = l_z if l_z is not None else zero
    #     l_ssl_h = l_h if l_h is not None else zero

    #     l_proto = self._ce(s(out["Pc_a"]), s(out["Pc_b"])) + \
    #         self._ce(s(out["Ps_a"]), s(out["Ps_b"]))

    #     # multi-view latent re-mask alignment (mean over the M views)
    #     preds_rm = out.get("pred_remask")
    #     if preds_rm:
    #         tgt = s(out["tgt_z"])
    #         l_remask = torch.stack([self._bgrl(s(p), tgt) for p in preds_rm]).mean()
    #     else:
    #         l_remask = zero

    #     # cross-bank orthogonality: penalise angular overlap between the community
    #     # (Mc) and structural (Ms) prototype banks so they learn distinct semantics.
    #     # Normalised -> pure angular penalty (cannot cheat by shrinking norms).
    #     if self.lambda_orth > 0:
    #         gram = F.normalize(self.Mc, dim=1) @ F.normalize(self.Ms, dim=1).t()
    #         l_orth = (gram ** 2).mean()
    #     else:
    #         l_orth = zero

    #     # Normalized mutual-information anti-collapse loss. Unlike marginal
    #     # entropy alone, this penalizes both single-prototype hard collapse
    #     # and identical uniform assignments. Its range is approximately [0, 1].
    #     if self.lambda_balance > 0:
    #         l_balance = 0.5 * (
    #             _normalized_mi_collapse_loss(s(out["Pc_a"]))
    #             + _normalized_mi_collapse_loss(s(out["Ps_a"]))
    #         )
    #     else:
    #         l_balance = zero

    #     total = (l_ssl_z + self.lambda_ssl_h * l_ssl_h
    #              + self.lambda_proto * l_proto + self.lambda_remask * l_remask
    #              + self.lambda_orth * l_orth + self.lambda_balance * l_balance)
    #     return {"total": total, "l_ssl_z": l_ssl_z, "l_ssl_h": l_ssl_h,
    #             "l_proto": l_proto, "l_remask": l_remask, "l_orth": l_orth,
    #             "l_balance": l_balance}
    def compute_loss(self, out: dict) -> dict:
        bs = out.get("batch_size")
        s = lambda t: self._seed_slice(t, bs)
        zero = out["Pc_a"].new_zeros(())

        # ---- SSL losses (unchanged) ----
        l_z = self._bgrl(s(out.get("pred_z")), s(out.get("tgt_z")))
        l_h = self._bgrl(s(out.get("pred_h")), s(out.get("tgt_h")))
        l_ssl_z = l_z if l_z is not None else zero
        l_ssl_h = l_h if l_h is not None else zero

        # Balanced cross-view prototype prediction.  Online view A updates the
        # encoder and the two online banks.  EMA view B and EMA banks generate
        # seed-only, stop-gradient Sinkhorn targets.
        if self.lambda_proto > 0:
            online_c = s(out["Qc"]) @ F.normalize(self.Mc, dim=1).t()
            online_s = s(out["Qs"]) @ F.normalize(self.Ms, dim=1).t()
            with torch.no_grad():
                target_c_logits = s(out["Qc_b"]) @ F.normalize(
                    self.target_Mc, dim=1
                ).t()
                target_s_logits = s(out["Qs_b"]) @ F.normalize(
                    self.target_Ms, dim=1
                ).t()
                target_c = _sinkhorn_balanced_assignments(
                    target_c_logits, self.sinkhorn_epsilon, self.sinkhorn_iters
                )
                target_s = _sinkhorn_balanced_assignments(
                    target_s_logits, self.sinkhorn_epsilon, self.sinkhorn_iters
                )
            log_p_c = F.log_softmax(online_c / self.student_tau, dim=1)
            log_p_s = F.log_softmax(online_s / self.student_tau, dim=1)
            ce_c = -(target_c * log_p_c).sum(dim=1).mean()
            ce_s = -(target_s * log_p_s).sum(dim=1).mean()
            l_proto = 0.5 * (ce_c + ce_s) / math.log(self.Mc.size(0))
        else:
            l_proto = zero

        # ---- Other losses (unchanged) ----
        preds_rm = out.get("pred_remask")
        l_remask = torch.stack([self._bgrl(s(p), s(out["tgt_z"])) for p in preds_rm]).mean() if preds_rm else zero

        if self.lambda_orth > 0:
            gram = F.normalize(self.Mc, dim=1) @ F.normalize(self.Ms, dim=1).t()
            l_orth = (gram ** 2).mean()
        else:
            l_orth = zero

        # Normalized MI uses seed-sliced online assignments in mini-batch mode.
        # It is non-negative and approximately bounded by [0, 1].
        if self.lambda_balance > 0:
            l_balance = 0.5 * (
                _normalized_mi_collapse_loss(s(out["Pc_a"]))
                + _normalized_mi_collapse_loss(s(out["Ps_a"]))
            )
        else:
            l_balance = zero

        total = (l_ssl_z + self.lambda_ssl_h * l_ssl_h
                + self.lambda_proto * l_proto + self.lambda_remask * l_remask
                + self.lambda_orth * l_orth + self.lambda_balance * l_balance)
        return {"total": total, "l_ssl_z": l_ssl_z, "l_ssl_h": l_ssl_h,
                "l_proto": l_proto, "l_remask": l_remask, "l_orth": l_orth,
                "l_balance": l_balance}

    @torch.no_grad()
    def diagnostics(self, out: dict) -> dict:
        """Monitoring scalars for the dual-memory mechanism.

            mean(g_c), mean(g_s)        : average memory gate weights (community / structural)
            H(Pc), H(Ps)                : mean assignment entropy of the two retrieval distributions
            ||Mc Ms^T||_F               : Frobenius norm of the cross-bank Gram matrix
                                            (raw trainable params; large => banks are aligned)
            corr(Qc, Qs)                : mean per-node cosine of the two queries (content Z vs
                                            structural Anorm*Z); high => banks see the same signal
                                            (the root cause of Mc/Ms convergence)
            agree(Pc, Ps)               : fraction of nodes whose top-1 community prototype index
                                            equals their top-1 structural index; ~1/K => the banks
                                            induce distinct partitions, high => same partition
        Gates are read from `out` (stashed by forward on the augment path); if absent
        they are simply omitted, so this never crashes on a partial `out` dict.
        """
        Pc, Ps = out["Pc_a"], out["Ps_a"]
        bs = out.get("batch_size")
        s = lambda t: self._seed_slice(t, bs)
        Pc, Ps = s(Pc), s(Ps)
        diag = {
            "ent_pc": -(Pc * (Pc + _EPS).log()).sum(1).mean(),
            "ent_ps": -(Ps * (Ps + _EPS).log()).sum(1).mean(),
            "mc_ms_frob": (self.Mc @ self.Ms.t()).norm(p="fro"),                 # raw params
            "mc_ms_frob_norm": (F.normalize(self.Mc, dim=1)
                                @ F.normalize(self.Ms, dim=1).t()).norm(p="fro"),  # angular / semantic
        }
        gc, gs = s(out.get("g_c")), s(out.get("g_s"))
        if gc is not None:
            diag["mean_gc"] = gc.mean()
        if gs is not None:
            diag["mean_gs"] = gs.mean()

        # Independent sigmoid gates do not compete, so their mean values are
        # not contribution percentages.  Report the actual gated residual
        # magnitudes relative to the base latent for ResidualFusion modes.
        if isinstance(self.fuse, ResidualFusion):
            z = s(out.get("Qc"))
            rc = s(out.get("Rc_a"))
            rs = s(out.get("Rs_a"))
            if z is not None and rc is not None and rs is not None:
                res_c_ratio, res_s_ratio = self.fuse.contribution_ratios(z, rc, rs)
                diag["res_c_ratio"] = res_c_ratio
                diag["res_s_ratio"] = res_s_ratio

        # query overlap: flattened cosine == mean per-node cosine (rows are unit-norm).
        qc, qs = s(out.get("Qc")), s(out.get("Qs"))
        if qc is not None and qs is not None:
            diag["q_corr"] = F.cosine_similarity(qc, qs, dim=1).mean()
        # assignment agreement: how often the two banks pick the same top-1 prototype slot.
        diag["agree"] = (Pc.argmax(1) == Ps.argmax(1)).float().mean()

        # effective #prototypes used = 1/Herfindahl of the hard-assignment usage.
        # Equals K when healthy; collapses to ~1-3 when prototypes die (the
        # diagnosed failure mode). Matches `active_protos` in diag_proto.py.
        def _eff(P):
            u = P.argmax(1).bincount(minlength=P.size(1)).float()
            u = u / (u.sum() + _EPS)
            return 1.0 / ((u * u).sum() + _EPS)
        diag["eff_c"] = _eff(Pc)
        diag["eff_s"] = _eff(Ps)

        def _intra_offdiag_sq(M):
            M = F.normalize(M, dim=1)
            gram_sq = (M @ M.t()).square()
            k = M.size(0)
            return (gram_sq.sum() - gram_sq.diagonal().sum()) / (k * (k - 1))

        diag["intra_c"] = _intra_offdiag_sq(self.Mc)
        diag["intra_s"] = _intra_offdiag_sq(self.Ms)
        student_pc = F.softmax(
            (qc @ F.normalize(self.Mc, dim=1).t()) / self.student_tau, dim=1
        )
        student_ps = F.softmax(
            (qs @ F.normalize(self.Ms, dim=1).t()) / self.student_tau, dim=1
        )
        diag["student_mi_c"] = 1.0 - _normalized_mi_collapse_loss(student_pc)
        diag["student_mi_s"] = 1.0 - _normalized_mi_collapse_loss(student_ps)
        log_k = math.log(student_pc.size(1))
        diag["student_ent_c"] = -(
            student_pc * student_pc.clamp_min(_EPS).log()
        ).sum(dim=1).mean() / log_k
        diag["student_ent_s"] = -(
            student_ps * student_ps.clamp_min(_EPS).log()
        ).sum(dim=1).mean() / log_k

        qc_b, qs_b = s(out.get("Qc_b")), s(out.get("Qs_b"))
        if qc_b is not None and qs_b is not None:
            target_c = _sinkhorn_balanced_assignments(
                qc_b @ F.normalize(self.target_Mc, dim=1).t(),
                self.sinkhorn_epsilon,
                self.sinkhorn_iters,
            )
            target_s = _sinkhorn_balanced_assignments(
                qs_b @ F.normalize(self.target_Ms, dim=1).t(),
                self.sinkhorn_epsilon,
                self.sinkhorn_iters,
            )
            uniform = 1.0 / Pc.size(1)
            for suffix, target in (("c", target_c), ("s", target_s)):
                marginal = target.mean(dim=0)
                diag[f"sink_dev_{suffix}"] = (marginal - uniform).abs().max()
                diag[f"sink_ent_{suffix}"] = -(
                    marginal * marginal.clamp_min(_EPS).log()
                ).sum() / math.log(target.size(1))
                diag[f"sink_cond_ent_{suffix}"] = -(
                    target * target.clamp_min(_EPS).log()
                ).sum(dim=1).mean() / math.log(target.size(1))
        return diag


# ---------------------------------------------------------------------- #
# training
# ---------------------------------------------------------------------- #
def _save_ckpt(model, opt, cfg, best_loss, path):
    save_checkpoint({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "cfg": cfg, "best_loss": best_loss}, path)


def plot_loss_curves(history, save_path, title="Loss curves"):
    """Plot per-epoch loss components to a PNG. Returns None (no-op) if matplotlib
    is unavailable, so training never depends on it. Plots every loss key present
    in the history records (gmcl3: total/l_ssl_z/l_ssl_h/l_proto/l_remask)."""
    if not history:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless-safe (GMCL2 has no display)
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    keys = [k for k in history[0] if k != "epoch"]
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    for k in keys:
        ax.plot(epochs, [h[k] for h in history], label=k, linewidth=1.3)
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title(title)
    ax.legend(framealpha=0.9); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(save_path, dpi=120); plt.close(fig)
    return save_path


@torch.no_grad()
def _quick_probe(model, data, cfg):
    """Fast linear-probe test accuracy for the training curve: a single fit at
    C=1 (no val C-grid), so it's much cheaper than the final reported probe."""
    model.eval()
    Z = get_embeddings(model, data, which=cfg.get("eval_embedding", "h"), cfg=cfg)
    y = data.y.detach().cpu().numpy()
    tr, te, _ = _get_masks(data, cfg, seed_offset=0)        # same masks every call
    res = evaluate_linear_probe(Z, y, tr, te, val_mask=None, max_iter=500)
    return float(res.get("test_accuracy", float("nan")))


def train_model(model, data, cfg, logger, profiler=None):
    dev_name = cfg.get("device", "cuda")
    if dev_name == "cuda" and not torch.cuda.is_available():
        dev_name = "cpu"
    device = torch.device(dev_name)
    setup_context = (
        profiler.phase(
            "training_setup", reset_cuda_peak=True, empty_cuda_cache=True
        ) if profiler is not None else nullcontext({})
    )
    with setup_context:
        model.to(device)
        minibatch = use_minibatch(cfg)
        if minibatch:
            # keep the full graph on CPU; only sampled subgraphs move to the device
            data = data.cpu()
            # role mode needs the full-graph structural cache precomputed + on device
            model.prepare_full_struct_cache(data, device)
            train_loader = build_train_loader(data, cfg)
            mb_cfg = cfg.get("minibatch", {}) or {}
            logger.info(f"  [minibatch] NeighborLoader on: batch_size="
                        f"{mb_cfg.get('batch_size')} num_neighbors="
                        f"{mb_cfg.get('num_neighbors', [10, 10])} "
                        f"batches/epoch={len(train_loader)}")
        else:
            data = data.to(device)
            train_loader = None

    epochs = int(cfg.get("epochs", 200))
    ema_beta = float(cfg.get("ema_beta", 0.99))
    grad_clip = float(cfg.get("grad_clip", 0.0))
    log_every = int(cfg.get("log_every", 10))
    save_ckpt = bool(cfg.get("save_ckpt", True))
    ckpt_dir = os.path.join(cfg.get("out_dir", "./outputs"),
                            cfg.get("experiment", "gmcl3"), "ckpt")

    params = [p for p in model.parameters() if p.requires_grad]
    # YAML/config overrides may parse the literal ``none`` as Python None.
    # Normalize optional string choices before calling ``lower`` so
    # ``--cfg scheduler=none`` reliably disables scheduling.
    optimizer_name = str(cfg.get("optimizer") or "adam").strip().lower()
    OptCls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    opt = OptCls(params, lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 0.0))
    sched_name = str(cfg.get("scheduler") or "none").strip().lower()
    if sched_name == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    elif sched_name == "step":
        sched = torch.optim.lr_scheduler.StepLR(
            opt, step_size=cfg.get("lr_step_size", 50), gamma=cfg.get("lr_gamma", 0.5))
    else:
        sched = None

    best_loss = float("inf")
    history = []
    metrics = []
    eval_every = int(cfg.get("eval_every", 0))

    def _train_step(batch):
        """One optimisation step on a (sub)graph; returns the loss dict."""
        out = model(batch, augment=True, is_minibatch=minibatch)
        losses = model.compute_loss(out)
        loss = losses["total"]
        opt.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        model.ema_step(ema_beta)
        return losses, out

    training_context = (
        profiler.phase(
            "training_optimization", reset_cuda_peak=True, empty_cuda_cache=True
        )
        if profiler is not None else nullcontext({})
    )
    with training_context as training_profile:
      for epoch in range(epochs):
        epoch_context = (
            profiler.child_timer(training_profile, "epochs", {"epoch": epoch})
            if profiler is not None else nullcontext({})
        )
        with epoch_context as epoch_profile:
            model.train()
            if minibatch:
                agg = {}
                diag_acc = {}
                nb = 0
                last_out = None
                for batch in train_loader:
                    batch = batch.to(device)
                    losses, out = _train_step(batch)
                    last_out = out
                    for k, v in losses.items():
                        agg[k] = agg.get(k, 0.0) + float(v.item())
                    try:
                        for k, v in model.diagnostics(out).items():
                            diag_acc[k] = diag_acc.get(k, 0.0) + float(v.item())
                    except Exception:
                        pass
                    nb += 1
                losses = {k: v / max(nb, 1) for k, v in agg.items()}
                out = last_out
                diag_vals = {k: v / max(nb, 1) for k, v in diag_acc.items()}
                if sched is not None:
                    sched.step()
            else:
                losses, out = _train_step(data)
                if sched is not None:
                    sched.step()
                try:
                    diag_vals = {k: float(v.item()) for k, v in model.diagnostics(out).items()}
                except Exception:
                    diag_vals = {}
                # Do not retain autograd graphs in ``history`` after a full-
                # graph epoch; this also gives inference a clean phase boundary.
                losses = {k: float(v.item()) for k, v in losses.items()}

            rec = {"epoch": epoch, **losses}
            history.append(rec)
            if save_ckpt and rec["total"] < best_loss:
                best_loss = rec["total"]
                _save_ckpt(model, opt, cfg, best_loss, os.path.join(ckpt_dir, "best.pt"))
            if logger and (epoch % log_every == 0 or epoch == epochs - 1):
                logger.info(f"[epoch {epoch:3d}] total={rec['total']:.4f} "
                            f"ssl_z={rec['l_ssl_z']:.4f} ssl_h={rec['l_ssl_h']:.4f} "
                            f"proto={rec['l_proto']:.4f} remask={rec['l_remask']:.4f} "
                            f"orth={rec['l_orth']:.4f} bal={rec['l_balance']:.4f}")
                if diag_vals and "ent_pc" in diag_vals:
                    gate_str = (f"mean(g_c)={diag_vals['mean_gc']:.3f} "
                                f"mean(g_s)={diag_vals['mean_gs']:.3f} "
                                if "mean_gc" in diag_vals else "")
                    extra = (f" corr(Qc,Qs)={diag_vals['q_corr']:.3f}" if "q_corr" in diag_vals else "") \
                            + (f" agree(Pc,Ps)={diag_vals['agree']:.3f}" if "agree" in diag_vals else "")
                    eff_str = (f" eff(Mc,Ms)={diag_vals['eff_c']:.1f},{diag_vals['eff_s']:.1f}"
                               if "eff_c" in diag_vals else "")
                    sink_str = (
                        f" sink_dev(c,s)={diag_vals['sink_dev_c']:.4f},{diag_vals['sink_dev_s']:.4f}"
                        f" sink_Hm(c,s)={diag_vals['sink_ent_c']:.3f},{diag_vals['sink_ent_s']:.3f}"
                        f" sink_Hq(c,s)={diag_vals['sink_cond_ent_c']:.3f},{diag_vals['sink_cond_ent_s']:.3f}"
                        if "sink_dev_c" in diag_vals else ""
                    )
                    health_str = (
                        f" student_MI(c,s)={diag_vals['student_mi_c']:.3f},{diag_vals['student_mi_s']:.3f}"
                        f" student_H(c,s)={diag_vals['student_ent_c']:.3f},{diag_vals['student_ent_s']:.3f}"
                        f" intra(c,s)={diag_vals['intra_c']:.4f},{diag_vals['intra_s']:.4f}"
                        if "student_mi_c" in diag_vals else ""
                    )
                    residual_str = (
                        f" res_ratio(c,s)={diag_vals['res_c_ratio']:.3f},"
                        f"{diag_vals['res_s_ratio']:.3f}"
                        if "res_c_ratio" in diag_vals else ""
                    )
                    logger.info(f"  [diag {epoch:3d}] {gate_str}"
                                f"H(Pc)={diag_vals['ent_pc']:.3f} H(Ps)={diag_vals['ent_ps']:.3f} "
                                f"||Mc Ms^T||_F={diag_vals['mc_ms_frob']:.3f} "
                                f"(norm={diag_vals['mc_ms_frob_norm']:.3f}){extra}{eff_str}"
                                f"{sink_str}{health_str}{residual_str}")
            if eval_every > 0 and (epoch % eval_every == 0 or epoch == epochs - 1):
                probe_context = (
                    profiler.child_timer(
                        training_profile, "periodic_evaluations", {"epoch": epoch}
                    ) if profiler is not None else nullcontext({})
                )
                with probe_context as probe_profile:
                    try:
                        acc = _quick_probe(model, data, cfg)
                        metrics.append({"epoch": epoch, "test_acc": acc})
                        model.train()
                        probe_profile["probe_status"] = "complete"
                        if logger:
                            logger.info(f"  [eval {epoch:3d}] test_acc={acc*100:.2f}")
                    except Exception as e:
                        probe_profile["probe_status"] = "skipped"
                        probe_profile["probe_error_type"] = type(e).__name__
                        if logger:
                            logger.warning(f"  [eval {epoch:3d}] skipped: {e}")
        # if profiler is not None and logger:
        #     logger.info(
        #         f"[profile:training/epoch_{epoch}] "
        #         f"wall={epoch_profile['wall_time_seconds']:.3f}s"
        #     )
      # The canonical optimization phase includes final checkpoint I/O, as do
      # the per-epoch best-checkpoint writes and the products baseline runner.
      if save_ckpt:
          _save_ckpt(model, opt, cfg, best_loss, os.path.join(ckpt_dir, "last.pt"))
    if profiler is not None and logger:
        log_profile(logger, "training_optimization", training_profile)
    return history, metrics


def _run_single_seed(cfg, data, tasks, logger, base_experiment,
                     seed, seed_index, n_seeds):
    """Build a fresh model, train it, and evaluate all ``tasks`` for one seed.

    Returns a record ``{"seed": seed, "<task>/<metric>": point_estimate}`` where
    the point estimate is the mean over that task's internal eval_runs (already
    computed by the task's summarize()). The dataset split is untouched -- on
    official-split datasets every seed reuses the identical masks, so the only
    seed-dependent variation is model init / augmentation / sampling. Per-seed
    checkpoints, results and curves are isolated under ``{base}_seed{seed}`` so
    they never clobber each other.
    """
    run_cfg = copy.deepcopy(cfg)
    run_cfg["seed"] = seed
    run_cfg["experiment"] = f"{base_experiment}_seed{seed}"
    set_seed(seed)
    logger.info(f"===== [{seed_index}/{n_seeds}] seed={seed} "
                f"(base {cfg.get('seed')} + {seed - int(cfg.get('seed', seed))}) =====")

    model = GMCL(run_cfg)
    model._eval_logger = logger
    if seed_index == 1:
        n_params = sum(p.numel() for p in model.parameters())
        logger.info(f"GMCL3 built ({n_params:,} params); encoder={run_cfg['encoder']} "
                    f"d={run_cfg['embed_dim']} K={run_cfg.get('prototype_num')} tau={run_cfg.get('tau')} "
                    f"student_tau={run_cfg.get('student_tau', 0.2)} "
                    f"sinkhorn=(eps={run_cfg.get('sinkhorn_epsilon', 0.05)},"
                    f"iters={run_cfg.get('sinkhorn_iters', 3)}) "
                    f"fusion={run_cfg.get('fusion')} lambda_ssl_h={run_cfg.get('lambda_ssl_h')} "
                    f"lambda_proto={run_cfg.get('lambda_proto')} lambda_orth={run_cfg.get('lambda_orth')} "
                    f"ema_beta={run_cfg.get('ema_beta')}")
        logger.info(f"  [re-mask] views={run_cfg.get('remask_views')} rate={run_cfg.get('remask_rate')} "
                    f"lambda_remask={run_cfg.get('lambda_remask')}")
        logger.info(f"  [struct_query] mode={run_cfg.get('struct_query', 'role')} "
                    f"multihop={run_cfg.get('struct_multihop', 2)} add_cc={run_cfg.get('struct_add_cc', False)}")

    seed_out = os.path.join(run_cfg.get("out_dir", "./outputs"), run_cfg["experiment"])
    dev_name = str(run_cfg.get("device") or "cuda")
    if dev_name.startswith("cuda") and not torch.cuda.is_available():
        dev_name = "cpu"
    profiler = RuntimeProfiler(torch.device(dev_name), torch_module=torch)
    profiler.payload.update({
        "runner": "DQ3",
        "seed": int(seed),
        "experiment": run_cfg["experiment"],
        "checkpoint_only": False,
        "no_eval": not bool(tasks),
    })
    run_started = time.perf_counter()
    record = {"seed": seed}
    result_tasks = []
    try:
        with profiler.phase(
            "training_preprocessing", reset_cuda_peak=True,
            empty_cuda_cache=True,
        ):
            if str(run_cfg.get("prototype_init", "random")).lower() == "kmeans":
                mb = run_cfg.get("minibatch", {}) or {}
                if mb.get("batch_size", 0) and int(mb["batch_size"]) > 0:
                    logger.warning(
                        "[warm_start] prototype_init=kmeans not supported in "
                        "minibatch mode; falling back to random init."
                    )
                else:
                    model.warm_start(
                        data, n_iters=int(run_cfg.get("kmeans_iters", 100))
                    )
                    logger.info(f"  [warm_start] KMeans init Mc/Ms (seed={seed})")
        history, metrics = train_model(
            model, data, run_cfg, logger, profiler=profiler
        )
        total_training = profiler.compose_phase(
            "training",
            [
                "training_preprocessing", "training_setup",
                "training_optimization",
            ],
            epochs_from="training_optimization",
        )
        log_profile(logger, "training", total_training)
        logger.info(f"pretraining finished (seed={seed}).")
        curve_png = os.path.join(seed_out, "loss_acc_curve.png")
        os.makedirs(os.path.dirname(curve_png), exist_ok=True)
        if plot_loss_and_acc(history, metrics, curve_png,
                             title=f"GMCL3 ({run_cfg['dataset']}, seed={seed})"):
            logger.info(f"saved loss+acc curve -> {curve_png}")

        eval_model = model
        if tasks:
            logger.info(
                "  [eval-cache] computing node representations once for all "
                "downstream tasks"
            )
            with profiler.phase(
                "inference", reset_cuda_peak=True, empty_cuda_cache=True,
                metadata={"shared_embedding_cache": True},
            ) as inference_profile:
                if use_minibatch(run_cfg):
                    cached_output = model.embed_full_graph(data, run_cfg)
                    eval_metadata = copy.deepcopy(
                        getattr(model, "_last_eval_metadata", {})
                    )
                else:
                    cached_output = model.embed(data)
                    eval_metadata = {
                        "inference": "exact_full_graph",
                        "cpu_stitching": False,
                        "requested_keys": [
                            k for k in cached_output if k not in ("Mc", "Ms")
                        ],
                    }
            inference_profile.update(copy.deepcopy(eval_metadata))
            log_profile(logger, "inference", inference_profile)
            run_cfg["evaluation_inference"] = eval_metadata
            eval_model = _CachedEmbeddingAdapter(cached_output, eval_metadata)
            logger.info(
                "  [eval-cache] ready; downstream tasks reuse the same "
                f"keys={list(k for k in cached_output if k not in ('Mc', 'Ms'))} "
                f"protocol={eval_metadata.get('inference', 'unknown')}"
            )
        for task in tasks:
            with profiler.phase(
                f"downstream/{task}", reset_cuda_peak=True
            ) as task_profile:
                task_name, stats, txt = run_downstream(
                    task, eval_model, data, run_cfg, logger
                )
            log_profile(logger, f"downstream/{task_name}", task_profile)
            run_cfg["runtime_profile"] = profiler.snapshot()
            _save_results_with_eval_metadata(
                run_cfg, task_name, stats, logger
            )
            result_tasks.append(task_name)
            for metric, ms in stats.items():
                record[f"{task_name}/{metric}"] = float(ms["mean"])
        return record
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
            profiler.compose_phase(
                "training",
                [
                    "training_preprocessing", "training_setup",
                    "training_optimization",
                ],
                epochs_from="training_optimization",
            )
            profile_path = os.path.join(seed_out, "runtime_profile.json")
            profiler.save(profile_path)
            final_profile = profiler.snapshot()
            run_cfg["runtime_profile"] = final_profile
            for task_name in result_tasks:
                attach_runtime_profile(
                    os.path.join(seed_out, f"results_{task_name}.json"),
                    final_profile,
                )
            logger.info(f"saved runtime profile -> {profile_path}")
        except Exception as profile_exc:
            if not measured_error_active:
                raise
            logger.error(
                "runtime profile finalization failed while preserving original "
                f"exception: {profile_exc}"
            )


def _validate_checkpoint_eval_cli(
    args,
    task_value=None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Reject ambiguous training/sweep options in checkpoint-only mode."""
    if args.no_eval:
        raise ValueError("--eval_ckpt cannot be combined with --no_eval")

    tasks = _parse_checkpoint_eval_tasks(task_value)

    explicit_training_options = {
        "--epochs": args.epochs,
        "--seed": args.seed,
        "--fusion": args.fusion,
        "--remask_views": args.remask_views,
        "--remask_rate": args.remask_rate,
        "--lambda_remask": args.lambda_remask,
        "--lambda_orth": args.lambda_orth,
        "--lambda_balance": args.lambda_balance,
        "--tau": args.tau,
        "--student_tau": args.student_tau,
        "--sinkhorn_epsilon": args.sinkhorn_epsilon,
        "--sinkhorn_iters": args.sinkhorn_iters,
        "--struct_query": args.struct_query,
        "--struct_multihop": args.struct_multihop,
        "--eval_every": args.eval_every,
        "--batch_size": args.batch_size,
        "--num_neighbors": args.num_neighbors,
    }
    used = [name for name, value in explicit_training_options.items()
            if value is not None]
    if args.struct_add_cc:
        used.append("--struct_add_cc")
    if used:
        raise ValueError(
            "--eval_ckpt restores all architecture/training fields from the "
            f"checkpoint; remove training option(s): {', '.join(used)}"
        )

    if args.seed_offsets is not None:
        offsets = _coerce_int_list(args.seed_offsets) or [0]
        if offsets != [0]:
            raise ValueError(
                "--eval_ckpt evaluates one saved model and does not support a "
                f"seed sweep; got seed_offsets={offsets}"
            )

    override_keys = _cfg_override_keys(args.cfg)
    unsafe = override_keys - _CHECKPOINT_EVAL_SAFE_PATHS
    if unsafe:
        raise ValueError(
            "--eval_ckpt --cfg overrides are limited to safe evaluation fields; "
            f"unsupported override(s): {sorted(unsafe)}"
        )
    return _parse_eval_embeddings(args.eval_embeddings), tasks


def _checkpoint_eval_selected_paths(args) -> set[str]:
    """Return safe runtime fields that should override the saved config."""
    selected = (set(_CHECKPOINT_EVAL_SAFE_PATHS) if args.config else set())
    selected.update(_cfg_override_keys(args.cfg))
    if args.dataset is not None:
        selected.add("dataset")
    if args.experiment is not None:
        selected.add("experiment")
    if args.device is not None:
        selected.add("device")
    if args.eval_batch_size is not None:
        selected.add("minibatch.eval_batch_size")
    if args.eval_num_neighbors is not None:
        selected.add("minibatch.eval_num_neighbors")
    return selected


def _load_checkpoint_eval_state(path: str) -> dict:
    if not path:
        raise ValueError("--eval_ckpt requires a checkpoint path")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"evaluation checkpoint does not exist: {path}")
    state = load_checkpoint(path, map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError("evaluation checkpoint must contain a state dictionary")
    if not isinstance(state.get("cfg"), dict) or not state["cfg"]:
        raise ValueError(
            "evaluation checkpoint has no usable state['cfg']; retrain/save with "
            "the current DQ3 checkpoint format"
        )
    if not isinstance(state.get("model"), dict):
        raise ValueError("evaluation checkpoint has no state['model'] weights")
    return state


def _evaluate_checkpoint_cached_embeddings(
    model,
    data,
    cfg: dict,
    embeddings,
    tasks,
    checkpoint_path: str,
    logger,
    profiler=None,
) -> dict:
    """Infer Z/H once, then run all requested tasks from the CPU cache."""
    modes = _parse_eval_embeddings(",".join(embeddings))
    parsed_tasks = _parse_checkpoint_eval_tasks(",".join(tasks))
    inference_cfg = copy.deepcopy(cfg)
    inference_cfg["eval_embedding"] = "concat"
    logger.info(
        "  [eval-checkpoint] computing Z and H once; "
        "NeighborLoader outputs are stitched on CPU"
    )
    inference_context = (
        profiler.phase(
            "inference", reset_cuda_peak=True, empty_cuda_cache=True,
            metadata={
                "shared_embedding_cache": True,
                "cached_embeddings": ["z", "h"],
                "checkpoint_only": True,
            },
        ) if profiler is not None else nullcontext({})
    )
    with inference_context as inference_profile:
        cached_output = model.embed_full_graph(data, inference_cfg)
    if profiler is not None:
        log_profile(logger, "inference", inference_profile)
    missing = [key for key in ("Z", "H") if key not in cached_output]
    if missing:
        raise RuntimeError(
            "checkpoint inference did not return the required shared cache "
            f"keys: {missing}"
        )

    metadata = copy.deepcopy(getattr(model, "_last_eval_metadata", {}))
    if profiler is not None:
        inference_profile.update(copy.deepcopy(metadata))
    metadata.update({
        "checkpoint_only": True,
        "checkpoint_path": os.path.abspath(checkpoint_path),
        "shared_embedding_cache": True,
        "cached_embeddings": ["z", "h"],
        "downstream_tasks": list(parsed_tasks),
    })
    eval_model = _CachedEmbeddingAdapter(cached_output, metadata)
    base_experiment = cfg.get("experiment", "gmcl3_checkpoint")
    results = {}
    for mode in modes:
        mode_cfg = copy.deepcopy(cfg)
        mode_cfg["eval_embedding"] = mode
        mode_cfg["experiment"] = f"{base_experiment}_eval_{mode}"
        mode_metadata = copy.deepcopy(metadata)
        mode_metadata["reported_embedding"] = mode
        mode_cfg["evaluation_inference"] = mode_metadata
        result_dir = os.path.join(
            mode_cfg.get("out_dir", "./outputs"), mode_cfg["experiment"])
        logger.info(
            f"  [eval-checkpoint:{mode}] frozen embedding from shared cache -> "
            f"{result_dir}"
        )
        mode_results = {}
        for task in parsed_tasks:
            phase_name = f"downstream/{mode}/{task}"
            task_context = (
                profiler.phase(phase_name, reset_cuda_peak=True)
                if profiler is not None else nullcontext({})
            )
            with task_context as task_profile:
                task_name, stats, _ = run_downstream(
                    task, eval_model, data, mode_cfg, logger
                )
            if profiler is not None:
                log_profile(logger, phase_name, task_profile)
                mode_cfg["runtime_profile"] = profiler.snapshot()
            _save_results_with_eval_metadata(
                mode_cfg, task_name, stats, logger
            )
            mode_results[task_name] = stats
        results[mode] = mode_results
    return results


def _run_checkpoint_evaluation(
    checkpoint_path: str,
    state: dict,
    cfg: dict,
    embeddings,
    tasks,
    logger,
) -> dict:
    """Load one DQ3 checkpoint strictly and run cached Z/H evaluation only."""
    set_seed(int(cfg.get("seed", 123)))
    dev_name = str(cfg.get("device") or "cuda")
    if dev_name == "cuda" and not torch.cuda.is_available():
        dev_name = "cpu"
    device = torch.device(dev_name)

    data = load_dataset(cfg["dataset"], cfg.get("data_root", "./data"))
    cfg = copy.deepcopy(cfg)
    cfg["num_nodes"] = int(data.num_nodes)
    is_featureless = (
        getattr(data, "x", None) is None
        or bool(getattr(data, "featureless", False))
    )
    if bool(cfg.get("featureless", False)) != is_featureless:
        raise ValueError(
            "checkpoint/data architecture mismatch: featureless flag differs "
            f"(checkpoint={cfg.get('featureless')}, dataset={is_featureless})"
        )
    if not is_featureless:
        checkpoint_features = int(cfg.get("num_features", -1))
        if checkpoint_features != int(data.num_features):
            raise ValueError(
                "checkpoint/data architecture mismatch: num_features differs "
                f"(checkpoint={checkpoint_features}, dataset={data.num_features})"
            )

    try:
        model = GMCL(cfg)
    except Exception as exc:
        raise RuntimeError(
            f"failed to rebuild DQ3 architecture from checkpoint cfg: {exc}"
        ) from exc
    try:
        model.load_state_dict(state["model"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "checkpoint weights do not strictly match the architecture rebuilt "
            f"from state['cfg']: {exc}"
        ) from exc
    model.to(device)
    model.eval()
    model._eval_logger = logger
    logger.info(
        f"loaded checkpoint strictly on CPU then moved model to {device}: "
        f"{checkpoint_path}"
    )
    logger.info(
        f"dataset={cfg['dataset']}  N={data.num_nodes}  E={data.num_edges}  "
        f"F={cfg.get('num_features')}  classes={data.num_classes}  device={device}"
    )
    profiler = RuntimeProfiler(device, torch_module=torch)
    profiler.payload.update({
        "runner": "DQ3",
        "experiment": cfg.get("experiment", "gmcl3_checkpoint"),
        "checkpoint_only": True,
        "checkpoint_source": os.path.abspath(checkpoint_path),
        "reported_embeddings": list(embeddings),
        "tasks": list(tasks),
    })
    run_started = time.perf_counter()
    try:
        return _evaluate_checkpoint_cached_embeddings(
            model, data.cpu(), cfg, embeddings, tasks, checkpoint_path, logger,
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
            base_dir = os.path.join(
                cfg.get("out_dir", "./outputs"),
                cfg.get("experiment", "gmcl3_checkpoint"),
            )
            profile_path = os.path.join(base_dir, "runtime_profile.json")
            profiler.save(profile_path)
            final_profile = profiler.snapshot()
            for mode in _parse_eval_embeddings(",".join(embeddings)):
                mode_dir = os.path.join(
                    cfg.get("out_dir", "./outputs"),
                    f"{cfg.get('experiment', 'gmcl3_checkpoint')}_eval_{mode}",
                )
                profiler.save(os.path.join(mode_dir, "runtime_profile.json"))
                for task in _parse_checkpoint_eval_tasks(",".join(tasks)):
                    attach_runtime_profile(
                        os.path.join(mode_dir, f"results_{task}.json"), final_profile
                    )
            logger.info(f"saved shared checkpoint runtime profile -> {profile_path}")
        except Exception as profile_exc:
            if not measured_error_active:
                raise
            logger.error(
                "runtime profile finalization failed while preserving original "
                f"exception: {profile_exc}"
            )


def _aggregate_multi_seed(records):
    """Aggregate per-seed records into {metric: {mean, std, min, max, vals}}.

    std uses ddof=0 (population) to match tasks/eval_utils.summarize()."""
    if not records:
        return {}
    keys = [k for k in records[0] if k != "seed"]
    agg = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in records], dtype=float)
        agg[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "vals": vals.tolist(),
        }
    return agg


def _aggregate_runtime_profiles(profiles):
    """Aggregate phase wall time and allocator peaks across completed seeds."""
    summary = {}
    phase_names = sorted({
        name for profile in profiles for name in profile.get("phases", {})
    })
    fields = (
        "wall_time_seconds", "peak_cuda_allocated_mib",
        "peak_cuda_reserved_mib",
    )
    for phase in phase_names:
        phase_summary = {}
        for field in fields:
            values = [
                profile.get("phases", {}).get(phase, {}).get(field)
                for profile in profiles
            ]
            values = [float(value) for value in values if value is not None]
            if values:
                arr = np.asarray(values, dtype=float)
                phase_summary[field] = {
                    "mean": float(arr.mean()), "std": float(arr.std()),
                    "min": float(arr.min()), "max": float(arr.max()),
                    "values": values,
                }
        if phase_summary:
            summary[phase] = phase_summary
    end_to_end = [
        profile.get("end_to_end_wall_time_seconds") for profile in profiles
    ]
    end_to_end = [float(value) for value in end_to_end if value is not None]
    if end_to_end:
        arr = np.asarray(end_to_end, dtype=float)
        summary["end_to_end"] = {"wall_time_seconds": {
            "mean": float(arr.mean()), "std": float(arr.std()),
            "min": float(arr.min()), "max": float(arr.max()),
            "values": end_to_end,
        }}
    return summary


def _format_multi_seed(agg, seeds):
    lines = [f"=== Multi-seed summary  seeds={seeds}  n={len(seeds)} ==="]
    cur_task = None
    for k in sorted(agg):
        task, _, metric = k.partition("/")
        if task != cur_task:
            cur_task = task
            lines.append(f"--- {task} ---")
        v = agg[k]
        lines.append(f"  {metric:<22s} {v['mean']*100:7.2f}  ± {v['std']*100:.2f}  "
                     f"[min {v['min']*100:.2f}  max {v['max']*100:.2f}]")
    return "\n".join(lines)

def load_config(path=None, overrides=None):
    if path is None:
        path = os.path.join(_ROOT, "config", "mini.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for kv in overrides or []:
        if "=" not in kv:
            raise SystemExit(f"--cfg expects key=value, got {kv!r}")
        k, v = kv.split("=", 1)
        _set_nested(cfg, k.strip(), v)
    return cfg

def _set_nested(cfg, dotted_key, value):
    keys = dotted_key.split(".")
    d = cfg
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = _parse_scalar(value)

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

def main():
    p = argparse.ArgumentParser(
        description="GMCL3 joint BGRL + balanced cross-view prototype pretraining"
    )
    p.add_argument("--config", default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--experiment", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None, help="base seed for the sweep (e.g. 123)")
    p.add_argument("--seed_offsets", default=None,
                   help="offsets run once each as seed=base+offset, e.g. 0,1,2,3,4,5 "
                        "(or [0,1,2,3,4,5]); overrides config seed_offsets; reports "
                        "mean±std across seeds. [0] = single run.")
    p.add_argument(
        "--fusion",
        default=None,
        help="decoupled|coupled|residual|dualhead (residual is single H-head)",
    )
    p.add_argument("--remask_views", type=int, default=None, help="M (number of masked views)")
    p.add_argument("--remask_rate", type=float, default=None, help="fraction of latent channels masked")
    p.add_argument("--lambda_remask", type=float, default=None, help="weight on L_remask")
    p.add_argument("--lambda_orth", type=float, default=None, help="weight on cross-bank orthogonality (Mc vs Ms)")
    p.add_argument(
        "--lambda_balance",
        type=float,
        default=None,
        help=(
            "weight on normalized MI prototype anti-collapse loss "
            "(non-negative, approximately [0,1]; 0=off, valid weight range "
            "[0,0.1], suggested start=0.01)"
        ),
    )
    p.add_argument("--tau", type=float, default=None,
                   help="temperature used only by prototype retrieval/fusion")
    p.add_argument("--student_tau", type=float, default=None,
                   help="student temperature for online prototype prediction (default: 0.2)")
    p.add_argument("--sinkhorn_epsilon", type=float, default=None,
                   help="temperature for balanced Sinkhorn targets (default: 0.05)")
    p.add_argument("--sinkhorn_iters", type=int, default=None,
                   help="number of Sinkhorn row/column normalization iterations (default: 3)")
    p.add_argument("--struct_query", default=None, help="how Qs is built: content|highpass|multihop|role")
    p.add_argument("--struct_multihop", type=int, default=None, help="hops k for multihop mode")
    p.add_argument("--struct_add_cc", action="store_true", help="add clustering coef to role features (small graphs)")
    p.add_argument("--eval_every", type=int, default=None, help="eval linear probe every N epochs for the acc curve; 0=off (default)")
    p.add_argument("--batch_size", type=int, default=None,
                   help=">0 -> NeighborLoader minibatch training; 0 (default) -> full-graph")
    p.add_argument("--num_neighbors", default=None, help="per-layer fanout, e.g. [10,10] or 10,10")
    p.add_argument("--eval_batch_size", type=int, default=None, help="inference batch size")
    p.add_argument("--eval_num_neighbors", default=None, help="inference fanout, e.g. [-1] for full nbhd")
    p.add_argument(
        "--eval_ckpt",
        default=None,
        help="checkpoint-only evaluation; restores architecture from state['cfg'] and skips training",
    )
    p.add_argument(
        "--eval_embeddings",
        default="z,h",
        help="comma list for --eval_ckpt: z,h (default: both; duplicates removed)",
    )
    p.add_argument("--no_eval", action="store_true")
    p.add_argument(
        "--tasks",
        default=None,
        help=(
            "comma list; training default node_classification,community_detection; "
            "--eval_ckpt supports either/both and defaults to node_classification"
        ),
    )
    p.add_argument("--cfg", action="append", default=[], help="overrides: key=value")
    args = p.parse_args()

    cfg = load_config(args.config, args.cfg)
    if args.dataset:
        cfg["dataset"] = args.dataset
    if args.experiment:
        cfg["experiment"] = args.experiment
    if args.device:
        cfg["device"] = args.device
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.fusion:
        cfg["fusion"] = args.fusion
        # Shared configs commonly carry dualhead's lambda_ssl_h=0.5.  Treat an
        # explicit residual mode selection as the residual single-head default
        # unless the user explicitly supplied a lambda_ssl_h override.
        ssl_h_overridden = any(
            str(item).partition("=")[0].strip() == "lambda_ssl_h"
            for item in args.cfg
        )
        if args.fusion.lower() == "residual" and not ssl_h_overridden:
            cfg["lambda_ssl_h"] = 1.0
    if args.remask_views is not None:
        cfg["remask_views"] = args.remask_views
    if args.remask_rate is not None:
        cfg["remask_rate"] = args.remask_rate
    if args.lambda_remask is not None:
        cfg["lambda_remask"] = args.lambda_remask
    if args.lambda_orth is not None:
        cfg["lambda_orth"] = args.lambda_orth
    if args.lambda_balance is not None:
        cfg["lambda_balance"] = args.lambda_balance
    if args.tau is not None:
        cfg["tau"] = args.tau
    if args.student_tau is not None:
        cfg["student_tau"] = args.student_tau
    if args.sinkhorn_epsilon is not None:
        cfg["sinkhorn_epsilon"] = args.sinkhorn_epsilon
    if args.sinkhorn_iters is not None:
        cfg["sinkhorn_iters"] = args.sinkhorn_iters
    if args.struct_query is not None:
        cfg["struct_query"] = args.struct_query
    if args.struct_multihop is not None:
        cfg["struct_multihop"] = args.struct_multihop
    if args.struct_add_cc:
        cfg["struct_add_cc"] = True
    if args.eval_every is not None:
        cfg["eval_every"] = args.eval_every
    cfg.setdefault("fusion", "dualhead")
    cfg.setdefault("eval_every", 0)
    cfg.setdefault("remask_views", 4)
    cfg.setdefault("remask_rate", 0.3)
    cfg.setdefault("lambda_remask", 1.0)
    cfg.setdefault("lambda_balance", 0.0)
    cfg.setdefault("student_tau", 0.2)
    cfg.setdefault("sinkhorn_epsilon", 0.05)
    cfg.setdefault("sinkhorn_iters", 3)

    mb = cfg.setdefault("minibatch", {})
    if not isinstance(mb, dict):
        mb = {}
        cfg["minibatch"] = mb
    if args.batch_size is not None:
        mb["batch_size"] = args.batch_size
    if args.num_neighbors is not None:
        nn = _parse_int_list(args.num_neighbors)
        if nn is not None:
            mb["num_neighbors"] = nn
    if args.eval_batch_size is not None:
        mb["eval_batch_size"] = args.eval_batch_size
    if args.eval_num_neighbors is not None:
        enn = _parse_int_list(args.eval_num_neighbors)
        if enn is not None:
            mb["eval_num_neighbors"] = enn

    if args.eval_ckpt:
        state = _load_checkpoint_eval_state(args.eval_ckpt)
        checkpoint_tasks = state["cfg"].get("tasks")
        # ``load_config(None)`` reads the legacy shared config, but that must
        # not silently change checkpoint-only's historical node-only default.
        # Only an explicitly supplied --config participates in this fallback.
        config_tasks = cfg.get("tasks") if args.config is not None else None
        task_value = (
            args.tasks if args.tasks is not None
            else config_tasks if config_tasks is not None
            else checkpoint_tasks
        )
        embeddings, tasks = _validate_checkpoint_eval_cli(args, task_value)
        selected_paths = _checkpoint_eval_selected_paths(args)
        eval_cfg = _restore_checkpoint_eval_config(
            state["cfg"], cfg, selected_paths
        )
        base_experiment = eval_cfg.get("experiment", "gmcl3_checkpoint")
        eval_out_dir = os.path.join(
            eval_cfg.get("out_dir", "./outputs"), base_experiment
        )
        logger = get_logger(log_dir=eval_out_dir)
        logger.info(
            "checkpoint-only evaluation: training and seed sweep are disabled; "
            f"embeddings={list(embeddings)} tasks={list(tasks)}"
        )
        logger.info(f"checkpoint architecture config: {state['cfg']}")
        logger.info(
            "safe runtime overrides: "
            f"{sorted(selected_paths)}; output base={base_experiment!r}"
        )
        _run_checkpoint_evaluation(
            args.eval_ckpt, state, eval_cfg, embeddings, tasks, logger
        )
        return

    base_seed = int(cfg.get("seed", 123))
    base_experiment = cfg.get("experiment", "gmcl3")

    # precedence: --seed_offsets (CLI) > config seed_offsets > [0] (single run)
    if args.seed_offsets is not None:
        offsets = _coerce_int_list(args.seed_offsets) or [0]
    else:
        offsets = _coerce_int_list(cfg.get("seed_offsets")) or [0]
    seeds = [base_seed + off for off in offsets]

    out_dir = os.path.join(cfg.get("out_dir", "./outputs"), base_experiment)
    logger = get_logger(log_dir=out_dir)
    logger.info(f"config: {cfg}")
    logger.info(f"multi-seed sweep: base_seed={base_seed} offsets={offsets} seeds={seeds}  "
                f"(single run when offsets=[0])")

    dev = cfg.get("device", "cuda")
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    device = torch.device(dev)

    data = load_dataset(cfg["dataset"], cfg.get("data_root", "./data"))

    # feature-less datasets (ogbl-ppa/ddi/collab) -> learnable nn.Embedding
    cfg["num_nodes"] = data.num_nodes
    if getattr(data, "x", None) is None or bool(getattr(data, "featureless", False)):
        cfg["featureless"] = True
        cfg["num_features"] = int(cfg.get("node_emb_dim", 64))
        logger.info(f"feature-less graph: using learnable node Embedding("
                    f"{data.num_nodes} x {cfg['num_features']}).")
    else:
        cfg["featureless"] = False
        cfg["num_features"] = data.num_features

    # full-graph -> device; mini-batch keeps `data` on CPU (batches move to GPU)
    if use_minibatch(cfg):
        data = data
    else:
        data = data.to(device)
    logger.info(f"dataset={cfg['dataset']}  N={data.num_nodes}  E={data.num_edges}  "
                f"F={cfg['num_features']}  classes={data.num_classes}  device={dev}")

    # On official-split datasets the public train/test masks are reused verbatim
    # across every seed, so the only seed-dependent variation is model init /
    # augmentation / sampling -- exactly what a mean±std sweep should isolate.
    has_public = all(getattr(data, m, None) is not None and int(getattr(data, m).sum()) > 0
                     for m in ("train_mask", "test_mask"))
    split_src = ("official/public" if (has_public and not cfg.get("force_random_split", False))
                 else "random")
    logger.info(f"node_classification split source: {split_src}  "
                f"(force_random_split={cfg.get('force_random_split', False)}); "
                f"masks are identical across all seeds")

    if args.no_eval:
        tasks = []
    else:
        tasks = list(_parse_training_tasks(args.tasks, cfg.get("tasks")))
        # Checkpoints must describe the tasks actually selected for this run;
        # otherwise a later checkpoint-only evaluation can revive stale YAML
        # tasks after a CLI override.  --no_eval deliberately leaves the
        # configured future-evaluation intent untouched.
        cfg["tasks"] = list(tasks)

    records = []
    for i, seed in enumerate(seeds, start=1):
        records.append(_run_single_seed(
            cfg, data, tasks, logger, base_experiment,
            seed=seed, seed_index=i, n_seeds=len(seeds)))

    agg = _aggregate_multi_seed(records)
    runtime_profiles = []
    runtime_profile_paths = []
    for seed in seeds:
        path = os.path.join(
            cfg.get("out_dir", "./outputs"),
            f"{base_experiment}_seed{seed}", "runtime_profile.json",
        )
        if os.path.isfile(path):
            with open(path) as f:
                runtime_profiles.append(json.load(f))
            runtime_profile_paths.append(path)
    runtime_agg = _aggregate_runtime_profiles(runtime_profiles)
    if agg:
        summary_txt = _format_multi_seed(agg, seeds)
        # print("\n" + summary_txt)
        logger.info("\n" + summary_txt)
    if runtime_agg.get("training", {}).get("wall_time_seconds"):
        timing = runtime_agg["training"]["wall_time_seconds"]
        logger.info(
            f"[profile:multi-seed/training] wall={timing['mean']:.3f}"
            f"±{timing['std']:.3f}s n={len(runtime_profiles)}"
        )
    if agg or runtime_agg:
        summary_path = os.path.join(out_dir, "multi_seed_summary.json")
        with open(summary_path, "w") as f:
            json.dump({
                "dataset": cfg["dataset"],
                "experiment": base_experiment,
                "base_seed": base_seed,
                "offsets": offsets,
                "seeds": seeds,
                "tasks": tasks,
                "split_source": split_src,
                "aggregated": agg,
                "per_seed": records,
                "runtime_profile_summary": runtime_agg,
                "runtime_profile_paths": runtime_profile_paths,
            }, f, indent=2)
        logger.info(f"saved multi-seed summary -> {summary_path}")


if __name__ == "__main__":
    main()
