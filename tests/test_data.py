"""Synthetic rows exercise the reader without opening the held-out split."""

import copy
import hashlib
import json

import pytest
import torch

from mix_reply.data import FEATURE_NAMES, collate, collect_texts, load_rows, message_labels


def example():
    return {
        "schema_version": "2.0-batch.1", "sample_id": "a", "group_id": "g",
        "conversation_id": "c", "pilot": True, "split": "train",
        "annotation": {"review_status": "approved"},
        "context": [
            {"message_id": "m1", "speaker_name": "Ann", "channel": "guild",
             "language": "en", "text": "When?"},
            {"message_id": "m2", "speaker_name": "Ann", "channel": "party",
             "language": "ja", "text": "何時？"},
            {"message_id": "m3", "speaker_name": None, "channel": None,
             "language": "und", "text": "8472"},
        ],
        "draft": {"text": "公会的ＡＮＮ，八点", "language": "zh-CN"},
        "label": {
            "target_message_ids": ["m1"],
            "candidate_groups": [{"draft_evidence": "八点", "message_ids": ["m1", "m2"]}],
            "no_target_reason": None,
        },
    }


def write_train(path, rows):
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (path / "data").mkdir(exist_ok=True)
    (path / "data/train.jsonl").write_bytes(raw)
    quality = {"sha256": {"train.jsonl": hashlib.sha256(raw).hexdigest()}}
    (path / "quality.json").write_text(json.dumps(quality), encoding="utf-8")


def test_load_rows_integrity_and_subset(tmp_path):
    first = example()
    empty = dict(first, sample_id="b", pilot=False, context=[], label={
        "target_message_ids": [], "candidate_groups": [], "no_target_reason": "INSUFFICIENT_CONTEXT",
    })
    write_train(tmp_path, [first, empty])
    assert load_rows(tmp_path, "train") == [first, empty]
    assert load_rows(tmp_path, "train", pilot_only=True) == [first]
    with pytest.raises(ValueError):
        load_rows(tmp_path, "validation", pilot_only=True)
    with pytest.raises(ValueError):
        load_rows(tmp_path, "../train")
    (tmp_path / "data/train.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_rows(tmp_path, "train")
    write_train(tmp_path, [first, first])
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        load_rows(tmp_path, "train")


@pytest.mark.parametrize("edit", [
    lambda r: r.update(schema_version="old"),
    lambda r: r.update(split="validation"),
    lambda r: r["annotation"].update(review_status="pending"),
    lambda r: r["context"][0].update(message_id="m2"),
    lambda r: r.update(context=[]),
    lambda r: r["label"].update(no_target_reason="NO_DIRECT_REPLY"),
    lambda r: r["label"].update(target_message_ids=["m4"]),
    lambda r: r["label"]["candidate_groups"][0].update(message_ids=["m1"]),
    lambda r: r["label"]["candidate_groups"][0].update(message_ids=["m1", "m1"]),
    lambda r: r["label"]["candidate_groups"][0].update(message_ids=["m2", "m1"]),
    lambda r: r["label"]["candidate_groups"][0].update(draft_evidence="十点"),
])
def test_bad_row_rejected(tmp_path, edit):
    row = example()
    edit(row)
    write_train(tmp_path, [row])
    with pytest.raises(ValueError, match="train.jsonl:1"):
        load_rows(tmp_path, "train")


def test_supervision_padding_and_prediction():
    row = example()
    assert message_labels(row) == [2, 1, 0]  # 确定优先
    zero = dict(row, context=row["context"][:1], label={
        "target_message_ids": [], "candidate_groups": [], "no_target_reason": "NO_DIRECT_REPLY",
    })
    empty = dict(zero, context=[])
    prediction = {"context": row["context"], "draft": row["draft"]}
    rows = [row, zero, empty, prediction]
    texts = collect_texts(rows)
    assert texts == ["When?", "何時？", "8472", "公会的ＡＮＮ，八点"]
    vectors = {text: torch.full((384,), float(i + 1)) for i, text in enumerate(texts)}
    result = collate(rows, vectors)
    assert result["history"].shape == (4, 3, 384)
    assert result["draft"].shape == (4, 384)
    assert result["features"].shape == (4, 3, len(FEATURE_NAMES)) == (4, 3, 10)
    assert result["labels"].tolist() == [
        [2, 1, 0], [0, -100, -100], [-100] * 3, [-100] * 3,
    ]
    assert result["mask"].sum(dim=1).tolist() == [3, 1, 0, 3]
    assert result["features"][0, 0].tolist() == pytest.approx([1, 0, 0, 0, 0, 1/3, 1, 1, 1, 1])
    assert result["features"][0, 2].tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]
    assert collate([empty], vectors)["labels"].tolist() == [[-100]]


def test_features_exclude_audit_data():
    row = example()
    modified = copy.deepcopy(row)
    modified.update(sample_id="x", group_id="y", scenario="ignored", annotation={})
    modified["context"][0].update(seconds_ago=1, speaker_id="u7", revision=4)
    modified["label"]["candidate_groups"][0]["draft_evidence"] = "公会"
    vectors = {text: torch.ones(384) for text in collect_texts([row])}
    result = collate([row, modified], vectors)
    assert all(torch.equal(tensor[0], tensor[1]) for tensor in result.values())
