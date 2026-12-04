
from __future__ import annotations

import numpy as np
import torch


def _minibatch_enabled(cfg) -> bool:
    if cfg is None:
        return False
    try:
        from utils.minibatch import use_minibatch
        return use_minibatch(cfg)
    except Exception:
        mb = (cfg.get("minibatch", {}) or {}) if isinstance(cfg, dict) else {}
        return int(mb.get("batch_size", 0)) > 0


def get_embeddings(model, data, which: str = "h", cfg=None) -> np.ndarray:
    if torch.is_tensor(model) or isinstance(model, np.ndarray):
        emb = model
    else:
        use_full = _minibatch_enabled(cfg)
        if use_full and hasattr(model, "embed_full_graph"):
            out = model.embed_full_graph(data, cfg)
        else:
            out = model.embed(data)
        which = (which or "h").lower()
        if which == "h":
            emb = out["H"]
        elif which == "z":
            emb = out["Z"]
        elif which in ("concat", "z_h"):
            emb = torch.cat([out["Z"], out["H"]], dim=1)
        else:
            raise ValueError(
                f"eval_embedding={which!r}; expected one of h|z|concat"
            )
    if torch.is_tensor(emb):
        emb = emb.detach().cpu().numpy()
    return np.asarray(emb, dtype=np.float32)


def summarize(runs):
    if not runs:
        return {}
    keys = runs[0].keys()
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=float)
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return out


def format_summary(stats, title=""):
    lines = []
    if title:
        lines.append(f"=== {title} ===")
    for k, v in stats.items():
        lines.append(f"  {k:<22s} {v['mean']*100:7.2f}  ± {v['std']*100:.2f}")
    return "\n".join(lines)
