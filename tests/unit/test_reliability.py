import pytest

from app.rag.state import GroundedAnswer
from evals.reliability import audit, data
from evals.reliability.extract import options, selected
from evals.reliability.generate import resolve


def test_extract_and_guard():
    row = {"searches": [[{"id": "a"}]]}
    docs = {"a": "## Heading\nAlpha. Beta."}
    choices = options(row, docs)
    assert selected(choices, [2, 1, 2]) == ("private_kb", "Beta. Alpha.", ["a"])
    assert selected(choices, [1, 5])[0] == "insufficient_evidence"
    for text, ids in [
        ("Insufficient evidence.", ["E1"]),
        ("code NS-401", ["E1"]),
        ("wrong", ["E3"]),
    ]:
        assert (
            resolve(row, GroundedAnswer(answer=text, evidence_ids=ids), docs)[0]
            == "insufficient_evidence"
        )


def test_metrics_exclude_missing_and_handle_no_positives():
    assert audit.agreement({"a": 1, "b": 0, "c": 1}, {"a": 0, "b": 1}) == dict(
        n=2, missing=1, agree=0, fp=1, fn=1
    )
    assert audit.refusals([(True, False)])["precision"] is None
    assert audit.refusals([(True, True), (True, False), (False, True)])["f1"] == 0.5


def test_conditions_do_not_rewrite_checked_text():
    from evals.reliability.sufficiency import apply

    row = {"answer": "Only after verification", "citations": ["a"], "source": "private_kb"}
    assert apply(row, True) is row
    blocked = apply(row, False)
    assert blocked["source"] == "insufficient_evidence" and blocked["citations"] == []
    assert row["answer"] == "Only after verification"


def test_unit_family_checks_requested_dimension_without_assuming_conversion():
    from evals.reliability.units import unit_gap

    assert unit_gap("How many minutes?", "Five attempts.")
    assert unit_gap("Limit in gigabytes?", "Check storage.")
    assert not unit_gap("How many hours?", "90 minutes.")
    assert not unit_gap("Size in gigabytes?", "512 MiB")
    assert not unit_gap("When do I contact support?", "After a failure.")


def test_units_reject_unrecognized_database(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "OUT", tmp_path)
    (tmp_path / "extract.db").write_text("unverified private input")
    with pytest.raises(ValueError, match="Unknown"):
        data.saved("units")
