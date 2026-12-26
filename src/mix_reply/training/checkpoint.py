from pathlib import Path
import torch
from ..models import ReplyModel
from ..data import FEATURE_NAMES
from ..utils.runtime import CLASSES, atomic_save


def save_checkpoint(path, model, optimizer, epoch, metadata, score):
    state = {"model": model.state_dict(), "epoch": epoch,
             "metadata": metadata, "macro_f1": score}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    atomic_save(state, path)


def load_checkpoint(run, dev):
    path = Path(run) / "checkpoints" / "best.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    if meta["features"] != list(FEATURE_NAMES) or meta["labels"] != list(CLASSES):
        raise ValueError("Checkpoint feature or class order differs from this project.")
    model = ReplyModel(**meta["config"]["model"])
    model.load_state_dict(state["model"])
    return model.to(dev).eval(), meta
