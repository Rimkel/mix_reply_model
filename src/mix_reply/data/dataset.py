"""读取一个指定的 JSONL 集合。原始行保留在内存中供分组评测。"""

import hashlib
import json
from pathlib import Path
from typing import Iterable


def message_labels(row: dict) -> list[int]:
    """按原顺序生成每条消息的标签。确定目标优先于同一消息的候选身份。"""
    label = row["label"]
    confirmed = set(label["target_message_ids"])
    possible = {mid for group in label["candidate_groups"] for mid in group["message_ids"]}
    return [
        2 if mid in confirmed else 1 if mid in possible else 0
        for mid in (m["message_id"] for m in row["context"])
    ]


def collect_texts(rows: Iterable[dict]) -> list[str]:
    """保留首次出现的顺序。向量缓存只以原文为键。"""
    unique = {}
    for row in rows:
        for msg in row["context"]:
            unique[msg["text"]] = None
        unique[row["draft"]["text"]] = None
    return list(unique)


def _require_text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid {field}")


def _validate(row: dict, split: str) -> None:
    if row["schema_version"] != "2.0-batch.1":
        raise ValueError("Unsupported schema_version")
    if row["split"] != split or type(row["pilot"]) is not bool or (row["pilot"] and split != "train"):
        raise ValueError("Inconsistent split or pilot flag")
    if row["annotation"]["review_status"] != "approved":
        raise ValueError("Sample must be approved")
    for field in ("sample_id", "group_id", "conversation_id"):
        _require_text(row[field], field)
    draft = row["draft"]["text"]
    _require_text(draft, "draft.text")
    if row["draft"]["language"] != "zh-CN":
        raise ValueError("Expected a Chinese draft")
    history = row["context"]
    if not isinstance(history, list) or len(history) > 32:
        raise ValueError("Expected 0–32 context messages")
    ids = []
    for msg in history:
        _require_text(msg["message_id"], "message_id")
        _require_text(msg["text"], "message.text")
        for key in ("speaker_name", "channel"):
            if msg[key] is not None:
                _require_text(msg[key], key)
        if msg["language"] not in ("en", "ja", "ko", "zh-CN", "und"):
            raise ValueError("Unsupported message language")
        ids.append(msg["message_id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate message_id")
    if sum(len(m["text"].encode("utf-16-le")) for m in history) > 24000:
        raise ValueError("Context exceeds 12,000 UTF-16 code units")

    def check_references(refs: list[str]) -> None:
        if not isinstance(refs, list) or refs != [mid for mid in ids if mid in refs]:
            raise ValueError("Unknown, duplicated or out-of-order message reference")

    label = row["label"]
    targets, groups = label["target_message_ids"], label["candidate_groups"]
    check_references(targets)
    if not isinstance(groups, list):
        raise ValueError("Invalid candidate_groups")
    seen = set()
    for group in groups:
        members, evidence = group["message_ids"], group["draft_evidence"]
        check_references(members)
        _require_text(evidence, "draft_evidence")
        key = (evidence, tuple(members))
        if len(members) < 2 or evidence not in draft or key in seen:
            raise ValueError("Invalid or duplicate candidate group")
        seen.add(key)
    reasons = (None,) if targets or groups else ("NO_DIRECT_REPLY", "INSUFFICIENT_CONTEXT")
    if label["no_target_reason"] not in reasons:
        raise ValueError("Inconsistent no_target_reason")


def load_rows(batch_dir: Path, split: str, pilot_only: bool = False) -> list[dict]:
    """只打开指定集合，校验 SHA-256 和监督约束。保留空窗口，便于统计。"""
    if split not in ("train", "validation", "test") or (pilot_only and split != "train"):
        raise ValueError("Choose train, validation or test. The pilot belongs to train.")
    root = Path(batch_dir)
    source = root / "data" / f"{split}.jsonl"
    quality = json.loads((root / "quality.json").read_text(encoding="utf-8"))
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != quality["sha256"][source.name]:
        raise ValueError(f"SHA-256 mismatch: {source}")
    seen = set()
    rows = []
    for index, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            _validate(row, split)
            if row["sample_id"] in seen:
                raise ValueError("Duplicate sample_id")
            seen.add(row["sample_id"])
            if not pilot_only or row["pilot"]:
                rows.append(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source}:{index}: {exc}") from exc
    if not rows:
        raise ValueError(f"No matching rows in {source}")
    return rows
