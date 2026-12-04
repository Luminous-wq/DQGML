import os

import torch


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    return torch.load(path, map_location=map_location)


def load_model(model, path: str, map_location: str = "cpu", strict: bool = True):
    """Load weights into a model, returning the model and the full state dict."""
    state = load_checkpoint(path, map_location=map_location)
    if "model" in state:
        model.load_state_dict(state["model"], strict=strict)
    else:
        model.load_state_dict(state, strict=strict)
    return model, state
