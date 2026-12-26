from collections import Counter
import json

from ..utils.runtime import resolve
from .dataset import load_rows, message_labels


def data_root(cfg):
    return resolve(cfg["dataset"]["directory"])


def load_part(cfg, split):
    pilot = cfg["dataset"]["pilot_only"] if split == "train" else False
    rows = load_rows(data_root(cfg), split, pilot_only=pilot)
    if any(r["schema_version"] != cfg["dataset"]["schema"] for r in rows):
        raise ValueError("Unexpected schema")
    return rows


def development(cfg):
    parts = {s: load_part(cfg, s) for s in ("train", "validation")}
    for key in ("sample_id", "conversation_id", "group_id"):
        if {r[key] for r in parts["train"]} & {r[key] for r in parts["validation"]}:
            raise ValueError(f"Train and validation share a {key}")
    return parts


def identities(cfg):
    quality = json.loads((data_root(cfg) / "quality.json").read_text("utf-8"))
    return quality["sha256"]


def summarize(rows):
    labels = Counter(y for row in rows for y in message_labels(row))
    return {"windows": len(rows), "nonempty": sum(bool(r["context"]) for r in rows),
            "groups": len({r["group_id"] for r in rows}), "labels": [labels[i] for i in range(3)]}
