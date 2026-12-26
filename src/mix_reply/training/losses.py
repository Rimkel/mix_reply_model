import torch
from torch.nn import functional as F
from ..data import message_labels


def class_weights(train_rows, mode):
    counts = torch.bincount(torch.tensor(
        [y for row in train_rows for y in message_labels(row)], dtype=torch.long
    ), minlength=3)
    if not counts.sum():
        raise ValueError("No supervised training positions")
    if mode == "sqrt_inverse":
        weights = counts.clamp_min(1).float().rsqrt()
        weights /= weights.mean()
    elif mode == "none":
        weights = torch.ones(3)
    else:
        raise ValueError(f"Unknown class weight mode {mode}")
    return counts, weights


def message_loss(logits, labels, weights):
    """Sum and effective weight, so every real message contributes exactly once."""
    total = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), weight=weights,
                            ignore_index=-100, reduction="sum")
    return total, weights[labels[labels != -100]].sum()
