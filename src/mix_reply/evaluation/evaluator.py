"""Window-level comparisons supplement the three-class, message-level scores."""

from .metrics import HISTORY_BINS, checked_windows, message_metrics, ratio


def _window_rate(windows, predicate):
    return ratio(sum(predicate(w) for w in windows), len(windows))


def _confirmed_exact(windows):
    return _window_rate(windows, lambda w: w.confirmed_exact)


def _pairs(windows):
    for w in windows:
        yield from zip(w.gold, w.predicted, strict=True)


def _no_target(windows):
    return {
        "any_reply": _window_rate(windows, lambda w: any(w.predicted)),
        "any_confirmed": _window_rate(windows, lambda w: 2 in w.predicted),
        "any_possible": _window_rate(windows, lambda w: 1 in w.predicted),
    }


def evaluate(rows, predictions):
    """Report message and exact-set scores. Empty windows count only as empty.

    A single-target hit requires the exact set of confirmed messages. Extra
    possible predictions are penalized by window_exact and per-class F1.
    For mixed replies, candidates also confirmed elsewhere are counted as
    confirmed, matching the training projection.
    """
    all_windows = list(checked_windows(rows, predictions))
    windows = [w for w in all_windows if w.gold]
    single = [w for w in windows if w.case == "single"]
    mixed = [w for w in windows if w.case == "mixed"]
    mixed_pairs = list(_pairs(mixed))
    cases = ("single", "multiple", "ambiguous", "mixed", "no_direct_reply", "insufficient_context")
    return {
        "samples": len(all_windows),
        "nonempty_windows": len(windows),
        "empty_windows": len(all_windows) - len(windows),
        **message_metrics(_pairs(windows)),
        "window_exact": _window_rate(windows, lambda w: w.gold == w.predicted),
        "confirmed_set_exact": _confirmed_exact(windows),
        "confirmed_set_exact_with_targets": _confirmed_exact([w for w in windows if 2 in w.gold]),
        "confirmed_set_exact_by_case": {
            case: _confirmed_exact([w for w in windows if w.case == case]) for case in cases
        },
        "single_target": {
            "all": _confirmed_exact(single),
            "last": _confirmed_exact([w for w in single if w.gold[-1] == 2]),
            "earlier": _confirmed_exact([w for w in single if w.gold[-1] != 2]),
            "by_history_length": {
                name: _confirmed_exact([w for w in single if low <= len(w.gold) <= high])
                for name, (low, high) in HISTORY_BINS.items()
            },
        },
        "mixed": {
            "confirmed_missed": ratio(
                sum(t == 2 and p != 2 for t, p in mixed_pairs),
                sum(t == 2 for t, _ in mixed_pairs),
            ),
            "possible_as_confirmed": ratio(
                sum(t == 1 and p == 2 for t, p in mixed_pairs),
                sum(t == 1 for t, _ in mixed_pairs),
            ),
        },
        "no_target": {
            reason: _no_target([w for w in windows if w.case == reason])
            for reason in ("no_direct_reply", "insufficient_context")
        },
    }
