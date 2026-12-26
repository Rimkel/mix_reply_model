"""将不同历史长度的窗口补齐，返回 CPU 上的一批张量。"""

from collections.abc import Mapping, Sequence

import torch

from .dataset import message_labels
from .features import FEATURE_NAMES, message_features


def collate(rows: Sequence[dict], embeddings: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """True 表示真实位置。未标注的预测行及一切补齐位置使用 -100。"""
    if not rows:
        raise ValueError("Cannot collate an empty batch")
    batch = len(rows)
    length = max(1, max(len(row["context"]) for row in rows))
    draft = torch.stack([embeddings[row["draft"]["text"]] for row in rows]).float()
    history = draft.new_zeros((batch, length, draft.shape[1]))
    features = torch.zeros(batch, length, len(FEATURE_NAMES), dtype=torch.float32)
    mask = torch.zeros(batch, length, dtype=torch.bool)
    labels = torch.full((batch, length), -100, dtype=torch.long)
    for i, row in enumerate(rows):
        n = len(row["context"])
        if not n:
            continue
        mask[i, :n] = True
        history[i, :n] = torch.stack([embeddings[msg["text"]] for msg in row["context"]])
        features[i, :n] = torch.tensor(message_features(row), dtype=torch.float32)
        if "label" in row:
            labels[i, :n] = torch.tensor(message_labels(row), dtype=torch.long)
    return {"history": history, "draft": draft, "features": features, "mask": mask, "labels": labels}
