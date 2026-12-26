"""Definitions shared by evaluation reports and error analysis."""

from dataclasses import dataclass

from mix_reply.data.dataset import message_labels

CLASSES = ("not_direct", "possible", "confirmed")
HISTORY_BINS = {"1-3": (1, 3), "4-7": (4, 7), "8-15": (8, 15), "16-32": (16, 32)}


def case_name(label):
    """Match batch-01's six reporting groups. These are never model targets."""
    if label["no_target_reason"]:
        return label["no_target_reason"].lower()
    targets = label["target_message_ids"]
    if label["candidate_groups"]:
        return "mixed" if targets else "ambiguous"
    return "single" if len(targets) == 1 else "multiple"


@dataclass
class Window:
    row: dict
    case: str
    gold: list[int]
    predicted: list[int]

    @property
    def confirmed_exact(self):
        return all((a == 2) == (b == 2) for a, b in zip(self.gold, self.predicted))


def checked_windows(rows, predictions):
    """Reject padding and shape errors instead of silently truncating predictions."""
    for row, predicted in zip(rows, predictions, strict=True):
        gold = message_labels(row)
        predicted = list(predicted)
        if len(predicted) != len(gold) or any(type(k) is not int or k not in (0, 1, 2) for k in predicted):
            raise ValueError(f"Expected one class ID per unpadded message for {row.get('sample_id')}")
        yield Window(row, case_name(row["label"]), gold, predicted)


def ratio(hits, total):
    """Keep denominators visible. A subgroup with no examples has no rate."""
    return {"hits": hits, "total": total, "rate": hits / total if total else None}


def message_metrics(pairs):
    """Confusion rows are gold, columns predicted. Use all three classes for macro F1."""
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    for gold, predicted in pairs:
        matrix[gold][predicted] += 1

    classes = {}
    for k, name in enumerate(CLASSES):
        tp = matrix[k][k]
        support = sum(matrix[k])
        predicted = sum(row[k] for row in matrix)
        classes[name] = {
            "support": support,
            "predicted": predicted,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
        }
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[k][k] for k in range(len(CLASSES)))
    return {
        "messages": total,
        "accuracy": correct / total if total else None,
        "macro_f1": sum(c["f1"] for c in classes.values()) / len(CLASSES),
        "class_order": list(CLASSES),
        "per_class": classes,
        "confusion_matrix": matrix,
        "possible_as_confirmed": ratio(matrix[1][2], sum(matrix[1])),
    }
