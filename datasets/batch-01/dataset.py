"""Model-facing view of Mix batch 01. No training dependency and no sentence-level target."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
INPUT_FIELDS = ("text", "speaker_name", "channel", "language")
CLASSES = ("not_direct", "possible", "confirmed")


def project(row):
    """Return one whole window, its complete draft, and one label per visible message."""
    history = row["context"]
    x = {"context": [{k: m[k] for k in INPUT_FIELDS} for m in history],
         "draft": row["draft"]["text"]}
    label = row["label"]
    sure = set(label["target_message_ids"])
    possible = {mid for group in label["candidate_groups"] for mid in group["message_ids"]}
    y = [2 if m["message_id"] in sure else 1 if m["message_id"] in possible else 0 for m in history]
    return x, y


def samples(split="train", *, pilot_only=False):
    """Yield (inputs, message_labels) for nonempty windows, without any audit fields."""
    if split not in {"train", "validation", "test"} or (pilot_only and split != "train"):
        raise ValueError("Select train, validation or test. The pilot belongs to train.")
    with (DATA / (split + ".jsonl")).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["annotation"]["review_status"] != "approved":
                raise ValueError("Unreviewed example " + row["sample_id"])
            if (not pilot_only or row["pilot"]) and row["context"]:
                yield project(row)


if __name__ == "__main__":
    for split in ("train", "validation", "test"):
        xx = list(samples(split))
        print(split, len(xx), "nonempty windows,", sum(len(y) for _, y in xx), "message labels")
