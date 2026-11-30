from src.models.cnn1d import CNN1D
from src.models.lstm import LSTMNet


def build_model(cfg):
    """Build a model from a settings dict (train.py arguments or a run's config.json).
    Missing keys fall back to the original defaults, so old runs can still be rebuilt."""
    name = cfg.get("model") or "cnn"
    if name == "cnn":
        return CNN1D(blocks=cfg.get("blocks", 3), width=cfg.get("width", 32))
    if name == "lstm":
        return LSTMNet(hidden=cfg.get("hidden", 48), chunk=cfg.get("chunk", 1),
                       frontend=cfg.get("frontend", "none"))
    raise ValueError(f"unknown model '{name}'")
