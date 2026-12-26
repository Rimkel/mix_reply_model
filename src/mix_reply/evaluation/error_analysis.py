"""One JSON-serializable record per imperfect window for offline inspection."""

from .metrics import CLASSES, checked_windows


def error_records(rows, predictions):
    """Keep the complete visible context so competing messages remain inspectable."""
    for w in checked_windows(rows, predictions):
        if w.gold == w.predicted:
            continue
        row = w.row
        yield {
            "sample_id": row["sample_id"],
            "scenario": row.get("scenario"),
            "case": w.case,
            "draft": row["draft"]["text"],
            "context": [
                {
                    "message_id": msg["message_id"],
                    "text": msg["text"],
                    "speaker_name": msg.get("speaker_name"),
                    "channel": msg.get("channel"),
                    "language": msg.get("language"),
                    "gold": CLASSES[gold],
                    "predicted": CLASSES[pred],
                    "mismatch": gold != pred,
                }
                for msg, gold, pred in zip(row["context"], w.gold, w.predicted, strict=True)
            ],
            "reason": row.get("annotation", {}).get("reason"),
        }
