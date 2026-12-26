from pathlib import Path
import json
import torch
from safetensors.torch import load_file
from ..data import collate, FEATURE_NAMES
from ..models import ReplyModel
from ..utils.runtime import CLASSES


def tensors(batch, device):
    return {k: v.to(device) for k, v in batch.items() if k != "labels"}


@torch.no_grad()
def probabilities(model, rows, embeddings, device, batch_size=32):
    model.eval()
    output = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        scores = model(**tensors(collate(chunk, embeddings), device)).softmax(-1).cpu()
        for row, window in zip(chunk, scores):
            output.append(window[:len(row["context"])])
    return output


def classify(model, rows, embeddings, device, batch_size=32):
    return [prob.argmax(-1).tolist() for prob in
            probabilities(model, rows, embeddings, device, batch_size)]


def load_bundle(path, device):
    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text("utf-8"))
    if meta["features"] != list(FEATURE_NAMES) or meta["labels"] != list(CLASSES):
        raise ValueError("Bundle has incompatible features or labels")
    model = ReplyModel(**meta["config"]["model"])
    model.load_state_dict(load_file(str(path / "reply.safetensors")))
    return model.to(device).eval(), meta
