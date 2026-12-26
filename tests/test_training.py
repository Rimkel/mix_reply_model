"""End-to-end checks on tiny artificial data, isolated from batch-01 and runs/."""
import json
import pytest
import torch

from mix_reply.data import collect_texts
from mix_reply.evaluation import evaluate
from mix_reply.inference.predictor import classify
from mix_reply.models import HashEncoder
from mix_reply.training.checkpoint import load_checkpoint
from mix_reply.training.losses import class_weights, message_loss
from mix_reply.training.trainer import fit
from mix_reply.utils.runtime import config, make_run


def tiny_rows():
    messages = [
        {"message_id": "a", "text": "How much is the toy boat?", "language": "en"},
        {"message_id": "b", "text": "飛行機はいくら？", "language": "ja"},
        {"message_id": "c", "text": "Is it sunny?", "language": "en"},
    ]
    return [
        {"sample_id": "toy1", "context": messages, "draft": {"text": "船十块"},
         "label": {"target_message_ids": ["a"], "candidate_groups": [], "no_target_reason": None}},
        {"sample_id": "toy2", "context": messages[:2], "draft": {"text": "十块"},
         "label": {"target_message_ids": [], "candidate_groups": [
             {"message_ids": ["a", "b"], "draft_evidence": "十块"}], "no_target_reason": None}},
        {"sample_id": "toy3", "context": messages[:1], "draft": {"text": "新地图在哪？"},
         "label": {"target_message_ids": [], "candidate_groups": [], "no_target_reason": "NO_DIRECT_REPLY"}},
        {"sample_id": "toy4", "context": [], "draft": {"text": "上个链接呢"},
         "label": {"target_message_ids": [], "candidate_groups": [], "no_target_reason": "INSUFFICIENT_CONTEXT"}},
    ]


def test_ignore_only_padding():
    counts, weights = class_weights(tiny_rows(), "sqrt_inverse")
    assert counts.tolist() == [3, 2, 1]
    assert weights[0] < weights[1] < weights[2]
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    total, mass = message_loss(logits, torch.tensor([[0, -100]]), weights)
    (total / mass).backward()
    assert logits.grad[0, 0].abs().sum() > 0
    assert logits.grad[0, 1].abs().sum() == 0


def test_tiny_checkpoint_round_trip(tmp_path):
    torch.set_num_threads(1)
    cfg = config()
    cfg["model"].update(hidden_dim=16, num_layers=1)
    cfg["train"].update(epochs=1, batch_size=2)
    rows = tiny_rows()
    texts = collect_texts(rows)
    vectors = dict(zip(texts, HashEncoder().encode(texts), strict=True))
    trial = make_run("tiny", tmp_path)
    with pytest.raises(FileExistsError):
        make_run("tiny", tmp_path)
    dev = torch.device("cpu")
    valid = rows[1:]
    # Only test serialization semantics on fixtures. Do not estimate model accuracy here.
    result = fit(cfg, rows[:1] + rows[3:], valid, vectors, trial, dev, {"fixture": True})
    model, meta = load_checkpoint(trial, dev)
    assert meta["counts"] == [2, 0, 1]
    report = evaluate(valid, classify(model, valid, vectors, dev))
    assert report["macro_f1"] == result["validation_macro_f1"]
    assert report["empty_windows"] == 1
    assert report == json.loads((trial / "metrics.json").read_text("utf-8"))["validation"]
    assert (trial / "checkpoints" / "last.pt").is_file()
