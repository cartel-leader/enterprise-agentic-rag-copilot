import pytest

from evals.regression import check, evaluate, replay


def test_dev_control_passes_and_regressions_fail():
    scores = evaluate(replay())
    check(scores)
    for metric, value in [
        ("recall", 0.95),
        ("citation_fact_recall", 0.95),
        ("correct_refusals", 9),
        ("false_refusals", 1),
        ("routing", 59),
    ]:
        with pytest.raises(ValueError, match=metric):
            check({**scores, metric: value})


def test_incomplete_control_cannot_pass():
    fixture = replay()
    fixture["cases"].pop("D001")
    with pytest.raises(ValueError, match="incomplete"):
        evaluate(fixture)


def test_unknown_sentence_fails_even_if_aggregate_would_pass():
    fixture = replay()
    fixture["cases"]["D001"]["picks"] = [999]
    with pytest.raises(ValueError, match="D001"):
        evaluate(fixture)
