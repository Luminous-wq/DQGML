"""Scalable PyG model cores for the ogbn-products SSL reproduction lane.

These implementations deliberately target NeighborLoader subgraphs.  Losses are
restricted to the seed rows (the first ``batch_size`` rows in a PyG sampled
batch), so every node contributes exactly once per pretraining epoch even though
sampled context nodes may occur in many batches.

This is a practical PyG adaptation, not a claim of bit-for-bit reproduction of
the original DGL/local-clustering training pipelines.  In particular GraphMAE2's
reported products result uses its official 256-node local-clustering ego graphs;
see ``scripts/run_graphmae2_official_products.sh`` for that separate lane.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines._common import drop_edge, sce_loss
from encoders import build_encoder


def _mlp(dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, hidden_dim), nn.PReLU(), nn.Linear(hidden_dim, dim))


def cosine_ema_beta(base_beta: float, update: int, total_steps: int) -> float:
    """Cosine schedule from ``base_beta`` to 1 over optimizer updates."""
    if not 0.0 <= base_beta <= 1.0:
        raise ValueError(f"EMA beta must be in [0, 1], got {base_beta}")
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    progress = min(max(float(update) / float(total_steps), 0.0), 1.0)
    return 1.0 - (1.0 - base_beta) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def _ema_update(online: nn.Module, target: nn.Module, beta: float) -> None:
    online_params = dict(online.named_parameters())
    for name, target_param in target.named_parameters():
        target_param.mul_(beta).add_(online_params[name].detach(), alpha=1.0 - beta)
    online_buffers = dict(online.named_buffers())
    for name, target_buffer in target.named_buffers():
        source = online_buffers[name]
        if target_buffer.is_floating_point():
            target_buffer.mul_(beta).add_(source.detach(), alpha=1.0 - beta)
        else:
            target_buffer.copy_(source)


def _mask_seed_nodes(seed_count: int, rate: float, device: torch.device) -> torch.Tensor:
    if not 0.0 < rate < 1.0:
        raise ValueError(f"mask_rate must be in (0, 1), got {rate}")
    count = max(1, min(seed_count, int(round(seed_count * rate))))
    return torch.randperm(seed_count, device=device)[:count]


def _column_feature_mask(x: torch.Tensor, rate: float) -> torch.Tensor:
    if rate <= 0:
        return x
    # BGRL/GRACE-style augmentation: sample one mask over feature columns and
    # apply it to every node in the view.
    mask = torch.rand(x.size(1), device=x.device) < rate
    out = x.clone()
    out[:, mask] = 0.0
    return out


class ProductsSSLBase(nn.Module):
    """Common interface used by the standalone runner."""

    method = "base"

    def configure_total_steps(self, total_steps: int) -> None:
        self.total_steps = max(1, int(total_steps))

    def ema_step(self) -> None:
        return None

    @torch.no_grad()
    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> dict[str, torch.Tensor]:
        self.eval()
        z = F.normalize(self.encoder(x, edge_index), p=2, dim=1)
        # All three baselines have one encoder representation.  H intentionally
        # aliases Z so H-only downstream commands use the same honest baseline.
        return {"Z": z, "H": z}


class ProductsBGRL(ProductsSSLBase):
    method = "bgrl"

    def __init__(self, cfg: dict):
        super().__init__()
        dim = int(cfg["model"]["embed_dim"])
        hidden = int(cfg["model"]["hidden_dim"])
        layers = int(cfg["model"]["num_layers"])
        dropout = float(cfg["model"].get("dropout", 0.0))
        self.encoder = build_encoder(
            cfg["model"]["encoder"], cfg["num_features"], hidden, dim, layers, dropout
        )
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.predictor = _mlp(dim, int(cfg["method_cfg"].get("predictor_hidden_dim", 2 * dim)))
        self.edge_rates = tuple(float(v) for v in cfg["method_cfg"]["drop_edge_rates"])
        self.feature_rates = tuple(float(v) for v in cfg["method_cfg"]["drop_feature_rates"])
        self.base_beta = float(cfg["method_cfg"].get("ema_beta", 0.99))
        self.total_steps = 1
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _cosine(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.normalize(pred, p=2, dim=1)
        target = F.normalize(target.detach(), p=2, dim=1)
        return (2.0 - 2.0 * (pred * target).sum(dim=1)).mean()

    def training_loss(self, batch) -> dict[str, torch.Tensor]:
        x, edge_index = batch.x, batch.edge_index
        seed_count = int(batch.batch_size)
        x1 = _column_feature_mask(x, self.feature_rates[0])
        x2 = _column_feature_mask(x, self.feature_rates[1])
        e1 = drop_edge(edge_index, self.edge_rates[0])
        e2 = drop_edge(edge_index, self.edge_rates[1])
        online1 = self.predictor(self.encoder(x1, e1))[:seed_count]
        online2 = self.predictor(self.encoder(x2, e2))[:seed_count]
        self.target_encoder.eval()
        with torch.no_grad():
            target1 = self.target_encoder(x1, e1)[:seed_count]
            target2 = self.target_encoder(x2, e2)[:seed_count]
        loss = 0.5 * (self._cosine(online1, target2) + self._cosine(online2, target1))
        return {"total": loss, "bgrl": loss}

    @torch.no_grad()
    def ema_step(self) -> None:
        beta = cosine_ema_beta(self.base_beta, int(self.ema_updates.item()), self.total_steps)
        _ema_update(self.encoder, self.target_encoder, beta)
        self.ema_updates.add_(1)


class ProductsGraphMAE(ProductsSSLBase):
    method = "graphmae"

    def __init__(self, cfg: dict):
        super().__init__()
        in_dim = int(cfg["num_features"])
        dim = int(cfg["model"]["embed_dim"])
        hidden = int(cfg["model"]["hidden_dim"])
        layers = int(cfg["model"]["num_layers"])
        dropout = float(cfg["model"].get("dropout", 0.0))
        mc = cfg["method_cfg"]
        self.mask_rate = float(mc.get("mask_rate", 0.5))
        self.replace_rate = float(mc.get("replace_rate", 0.0))
        self.alpha = float(mc.get("alpha", 3.0))
        self.encoder = build_encoder(
            cfg["model"]["encoder"], in_dim, hidden, dim, layers, dropout
        )
        self.encoder_to_decoder = nn.Linear(dim, dim, bias=False)
        self.decoder = build_encoder(
            cfg["model"]["encoder"], dim, hidden, in_dim,
            int(mc.get("decoder_layers", 1)), 0.0,
        )
        self.enc_mask_token = nn.Parameter(torch.zeros(1, in_dim))
        nn.init.xavier_normal_(self.enc_mask_token)

    def _mask_input(self, x: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        random_count = int(round(nodes.numel() * self.replace_rate))
        shuffled = nodes[torch.randperm(nodes.numel(), device=x.device)]
        random_nodes, token_nodes = shuffled[:random_count], shuffled[random_count:]
        if random_nodes.numel():
            source = torch.randint(0, x.size(0), (random_nodes.numel(),), device=x.device)
            out[random_nodes] = x[source]
        out[token_nodes] = 0.0
        out[token_nodes] += self.enc_mask_token
        return out

    def training_loss(self, batch) -> dict[str, torch.Tensor]:
        seed_count = int(batch.batch_size)
        masked = _mask_seed_nodes(seed_count, self.mask_rate, batch.x.device)
        h = self.encoder(self._mask_input(batch.x, masked), batch.edge_index)
        # GraphMAE's fixed re-mask is applied to the same nodes masked at input.
        # The original implementation zeros these latent rows before decoding.
        decoder_input = self.encoder_to_decoder(h)
        decoder_input = decoder_input.clone()
        decoder_input[masked] = 0.0
        recon = self.decoder(decoder_input, batch.edge_index)
        loss = sce_loss(recon[masked], batch.x[masked], alpha=self.alpha)
        return {"total": loss, "reconstruction": loss}


class ProductsGraphMAE2(ProductsSSLBase):
    method = "graphmae2"

    def __init__(self, cfg: dict):
        super().__init__()
        in_dim = int(cfg["num_features"])
        dim = int(cfg["model"]["embed_dim"])
        hidden = int(cfg["model"]["hidden_dim"])
        layers = int(cfg["model"]["num_layers"])
        dropout = float(cfg["model"].get("dropout", 0.0))
        mc = cfg["method_cfg"]
        self.mask_rate = float(mc.get("mask_rate", 0.5))
        self.remask_rate = float(mc.get("remask_rate", 0.5))
        self.num_remasking = int(mc.get("num_remasking", 3))
        self.alpha = float(mc.get("alpha", 3.0))
        self.latent_weight = float(mc.get("latent_weight", 1.0))
        self.base_beta = float(mc.get("ema_beta", 0.996))
        self.ema_schedule = str(mc.get("ema_schedule", "constant")).lower()
        self.edge_drop_rate = float(mc.get("drop_edge_rate", 0.0))
        self.encoder = build_encoder(
            cfg["model"]["encoder"], in_dim, hidden, dim, layers, dropout
        )
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.encoder_to_decoder = nn.Linear(dim, dim, bias=False)
        self.decoder = build_encoder(
            cfg["model"]["encoder"], dim, hidden, in_dim,
            int(mc.get("decoder_layers", 1)), 0.0,
        )
        projection_hidden = int(mc.get("projector_hidden_dim", dim))
        self.projector = _mlp(dim, projection_hidden)
        self.target_projector = copy.deepcopy(self.projector).requires_grad_(False)
        self.predictor = nn.Sequential(nn.PReLU(), nn.Linear(dim, dim))
        self.enc_mask_token = nn.Parameter(torch.zeros(1, in_dim))
        self.dec_mask_token = nn.Parameter(torch.zeros(1, dim))
        nn.init.xavier_normal_(self.enc_mask_token)
        nn.init.xavier_normal_(self.dec_mask_token)
        nn.init.xavier_normal_(self.encoder_to_decoder.weight, gain=1.414)
        self.total_steps = 1
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))

    def training_loss(self, batch) -> dict[str, torch.Tensor]:
        x, edge_index = batch.x, batch.edge_index
        seed_count = int(batch.batch_size)
        input_mask = _mask_seed_nodes(seed_count, self.mask_rate, x.device)
        masked_x = x.clone()
        masked_x[input_mask] = 0.0
        masked_x[input_mask] += self.enc_mask_token
        online_edge_index = drop_edge(edge_index, self.edge_drop_rate)
        target_edge_index = drop_edge(edge_index, self.edge_drop_rate)
        encoded = self.encoder(masked_x, online_edge_index)

        # Official GraphMAE2's LC sampler supplies center/target rows for latent
        # prediction.  NeighborLoader seed rows are the direct PyG analogue.
        self.target_encoder.eval()
        self.target_projector.eval()
        with torch.no_grad():
            latent_target = self.target_projector(
                self.target_encoder(x, target_edge_index)[:seed_count]
            )
        latent_pred = self.predictor(self.projector(encoded[:seed_count]))
        latent = sce_loss(latent_pred, latent_target, alpha=1.0)

        origin = self.encoder_to_decoder(encoded)
        recon_losses = []
        # Official random re-mask: mask node rows (not feature dimensions), use
        # one rate, and repeat independently num_remasking times.  Reconstruction
        # remains evaluated on the original input-mask seed rows.
        for _ in range(self.num_remasking):
            count = max(1, min(origin.size(0), int(round(origin.size(0) * self.remask_rate))))
            remasked = torch.randperm(origin.size(0), device=x.device)[:count]
            decoder_input = origin.clone()
            decoder_input[remasked] = 0.0
            decoder_input[remasked] += self.dec_mask_token
            recon = self.decoder(decoder_input, edge_index)
            recon_losses.append(sce_loss(recon[input_mask], x[input_mask], alpha=self.alpha))
        reconstruction = torch.stack(recon_losses).sum()
        total = reconstruction + self.latent_weight * latent
        return {"total": total, "reconstruction": reconstruction, "latent": latent}

    @torch.no_grad()
    def ema_step(self) -> None:
        beta = self.base_beta
        if self.ema_schedule == "cosine":
            beta = cosine_ema_beta(self.base_beta, int(self.ema_updates.item()), self.total_steps)
        elif self.ema_schedule != "constant":
            raise ValueError(f"unknown GraphMAE2 EMA schedule {self.ema_schedule!r}")
        _ema_update(self.encoder, self.target_encoder, beta)
        _ema_update(self.projector, self.target_projector, beta)
        self.ema_updates.add_(1)


MODEL_REGISTRY = {
    "bgrl": ProductsBGRL,
    "graphmae": ProductsGraphMAE,
    "graphmae2": ProductsGraphMAE2,
}


def build_products_ssl_model(cfg: dict) -> ProductsSSLBase:
    method = str(cfg["method"]).lower()
    try:
        return MODEL_REGISTRY[method](cfg)
    except KeyError as exc:
        raise ValueError(f"unsupported method {method!r}; choose {sorted(MODEL_REGISTRY)}") from exc
