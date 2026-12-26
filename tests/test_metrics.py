"""Synthetic checks only. No benchmark or held-out data are read."""

import json

import pytest

from mix_reply.evaluation import baseline_predictions, error_records, evaluate


def row(n=3, targets=(), possible=(), reason=None):
    ids = [f"m{i}" for i in range(n)]
    return {
        "sample_id": "fixture",
        "context": [{"message_id": mid, "text": mid} for mid in ids],
        "draft": {"text": "reply"},
        "label": {
            "target_message_ids": [ids[i] for i in targets],
            "candidate_groups": [{"message_ids": [ids[i] for i in possible]}] if possible else [],
            "no_target_reason": reason,
        },
    }


def test_matrix_orientation_and_macro_f1():
    # Gold [2, 1, 1, 0], predicted [2, 2, 1, 0].
    data = [row(4, targets=(0,), possible=(1, 2))]
    result = evaluate(data, [[2, 2, 1, 0]])
    assert result["confusion_matrix"] == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
    assert result["per_class"]["possible"]["recall"] == 0.5
    assert result["per_class"]["confirmed"]["precision"] == 0.5
    assert result["macro_f1"] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3)
    assert result["possible_as_confirmed"]["rate"] == 0.5
    assert result["mixed"]["possible_as_confirmed"]["rate"] == 0.5
    assert result["mixed"]["confirmed_missed"]["rate"] == 0
    assert result["confirmed_set_exact"]["rate"] == 0
    assert result["single_target"]["all"]["total"] == 0
    json.dumps(result, allow_nan=False)


def test_single_target_and_exact_sets():
    rows = [row(targets=(0,)), row(5, targets=(4,)), row(targets=(0, 1))]
    pred = [[2, 0, 2], [0, 1, 0, 0, 2], [2, 2, 0]]
    result = evaluate(rows, pred)
    assert result["single_target"]["all"] == {"hits": 1, "total": 2, "rate": 0.5}
    assert result["single_target"]["earlier"]["rate"] == 0
    assert result["single_target"]["last"]["rate"] == 1
    assert result["single_target"]["by_history_length"]["4-7"]["rate"] == 1
    assert result["confirmed_set_exact"]["hits"] == 2
    assert result["window_exact"]["hits"] == 1
    assert result["confirmed_set_exact_by_case"]["multiple"]["rate"] == 1


def test_empty_and_no_target_denominators():
    rows = [
        row(0, reason="INSUFFICIENT_CONTEXT"),
        row(1, reason="INSUFFICIENT_CONTEXT"),
        row(2, reason="NO_DIRECT_REPLY"),
        row(1, reason="NO_DIRECT_REPLY"),
    ]
    result = evaluate(rows, [[], [1], [1, 2], [0]])
    assert result["empty_windows"] == 1 and result["messages"] == 4
    assert result["confirmed_set_exact"]["total"] == 3
    assert result["no_target"]["insufficient_context"]["any_reply"]["rate"] == 1
    assert result["no_target"]["insufficient_context"]["any_confirmed"]["rate"] == 0
    assert result["no_target"]["no_direct_reply"]["any_reply"]["rate"] == 0.5
    assert result["possible_as_confirmed"]["rate"] is None
    assert evaluate(rows[:1], [[]])["macro_f1"] == 0.0


def test_confirmed_priority_and_error_records():
    mixed = row(targets=(0,), possible=(0, 1))
    result = evaluate([mixed], [[1, 1, 0]])
    assert result["mixed"]["confirmed_missed"]["rate"] == 1
    errors = list(error_records([mixed, mixed], [[1, 1, 0], [2, 1, 0]]))
    assert len(errors) == 1 and errors[0]["case"] == "mixed"
    assert errors[0]["context"][0]["gold"] == "confirmed"
    assert [m["mismatch"] for m in errors[0]["context"]] == [True, False, False]
    json.dumps(errors, allow_nan=False)


@pytest.mark.parametrize("predictions", [[], [[0]], [[0, 1, -100]], [[0, 1, 3]], [[0, 0, 0], []]])
def test_misaligned_predictions_fail(predictions):
    with pytest.raises(ValueError):
        evaluate([row(targets=(0,))], predictions)


def test_baselines_ignore_gold_and_handle_empty_and_ties():
    import torch

    rows = [row(0), row(3), row(2)]
    for r in rows:
        del r["label"]
    vectors = {
        "m0": torch.tensor([1.0, 0.0]),
        "m1": torch.tensor([3.0, 0.0]),
        "m2": torch.tensor([8.0, 6.0]),
        "reply": torch.tensor([2.0, 0.0]),
    }
    assert baseline_predictions(rows, "last") == [[], [0, 0, 2], [0, 2]]
    assert baseline_predictions(rows, "cosine", vectors) == [[], [0, 2, 0], [0, 2]]
    with pytest.raises(ValueError):
        baseline_predictions(rows, "cosine")
    with pytest.raises(ValueError):
        baseline_predictions(rows, "invalid")
