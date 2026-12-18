import json
import sqlite3
from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest

from app.rag.state import GroundedAnswer
from evals.reliability import audit, data, evaluate, grading, quota
from evals.reliability.extract import options, selected
from evals.reliability.generate import resolve


@pytest.fixture
def db():
    conn = sqlite3.connect(":memory:")
    yield conn
    conn.close()


def item(cid="D001"):
    return grading.Item("quality", {"id": cid, "reference": "expected", "answer": "text"}, cid)


def grade(cid="D001", label="C"):
    return dict(id=cid, label=label, relevant=True)


def test_strict_response_ids_and_partial_retries():
    a, b = item(), item("D002")

    def parse(*rows):
        return grading.validated(json.dumps(dict(results=list(rows))), [a, b])

    assert not grading.validated("broken", [a])
    assert not grading.validated('{"results":[],"results":[]}', [a])
    assert not parse(grade(), grade())
    assert not parse(grade("D999"))
    assert not parse(dict(grade(), relevant="true"))
    assert not parse(dict(grade(), reasoning="private"))
    assert parse(grade(), grade("D002", "bad")) == {a.id: grade()}
    assert parse(grade("D002"), grade()) == {b.id: grade(b.id), a.id: grade()}


def test_blind_support_and_unknown_evidence():
    a = grading.Item("support", dict(id="a", sentences=["x"], passages={"1": "x"}), "sig")
    assert "reference" not in json.dumps(grading.body([a]))
    for links in ([[2]], [[True]], [], [[1, 1]]):
        assert not grading.validated(json.dumps({"results": [dict(id="a", links=links)]}), [a])
    with pytest.raises(ValueError):
        grading.body([a, item()])
    with pytest.raises(ValueError):
        grading.body([a, a])


def test_privacy_and_account_gate(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "candidate10.db").write_text("uploaded document")
    for s in ("candidate", "production", "holdout", "../uploads"):
        with pytest.raises(ValueError):
            data.saved(s)
    monkeypatch.delenv("GROQ_FREE_ONLY", raising=False)
    with pytest.raises(quota.Pause):
        evaluate.account()
    with pytest.raises(ValueError):
        quota.Limits(rpd=101)


def test_cache_invalidates_provider_content_and_rubric(monkeypatch):
    a = item()
    original = grading.cache_key(a, "x", "single")
    assert original != grading.cache_key(a, "other", "single")
    assert original != grading.cache_key(replace(a, signature="new evidence"), "x", "single")
    assert original != grading.cache_key(a, "x", "paired")
    monkeypatch.setattr(grading, "RUBRIC", "new")
    assert original != grading.cache_key(a, "x", "single")


def test_resume_retries_only_missing_samples(db):
    a, b = item(), item("D002")
    p = Mock(identity="fake")
    p.post.side_effect = [{a.id: grade()}, {b.id: grade(b.id)}]
    session = evaluate.Session(db, p, Mock())
    result = session.collect([a, b], mode="paired")
    assert set(result) == {a.id, b.id}
    assert p.post.call_args_list[1].args == ([b], True)
    assert evaluate.Session(db, p).collect([a, b], mode="paired") == result
    assert p.post.call_count == 2


@pytest.mark.parametrize("disagree", [False, True])
def test_batch_gate(db, disagree):
    provider = Mock(identity="mock")

    def post(group, retry):
        return {i.id: grade(i.id, "W" if len(group) > 1 and disagree else "C") for i in group}

    provider.post.side_effect = post
    result = evaluate.Session(db, provider).execute(
        [item(i) for i in (*evaluate.PILOT, "x", "y")], 2
    )
    assert result["batch"] == (1 if disagree else 2)
    assert len(result["results"]["quality"]) == 8


def test_rolling_limits_and_retry_after(db):
    now = [100.0]

    def advance(t):
        now[0] += t

    ledger = quota.Ledger(db, quota.Limits(rpm=1, rpd=2), lambda: now[0], advance)
    rid = ledger.reserve(200)
    ledger.finish(rid, 429, {"retry-after": "61"})
    ledger.reserve(100)
    assert now[0] >= 161
    with pytest.raises(quota.Pause):
        ledger.reserve(100)
    advance(86401)
    ledger.reserve(100)
    assert quota.delay("Thu, 01 Jan 1970 00:01:30 GMT", 60) == 30


def test_crash_reservations_and_quota_pause(db):
    limits = quota.Limits(tpm=1000, tpd=1000)
    ledger = quota.Ledger(db, limits)
    ledger.reserve(910)
    with pytest.raises(quota.Pause):
        quota.Ledger(db, limits).reserve(80)
    assert ledger.reserve(80, retry=True)
    with pytest.raises(quota.Pause):
        ledger.reserve(1001)


def test_network_errors_are_bounded_and_redacted(db):
    client = Mock()
    client.post.side_effect = httpx.ConnectError("sensitive")
    session = evaluate.Session(db, evaluate.Groq(client, quota.Ledger(db, quota.Limits())), Mock())
    assert session.collect([item()]) == {}
    assert client.post.call_count == 3
    assert "sensitive" not in str(list(db.iterdump()))
    assert session.collect([item()]) == {}
    assert client.post.call_count == 3


def test_no_switching_on_unexpected_model(db):
    client = Mock()
    client.post.return_value = httpx.Response(200, json={"model": "other"})
    with pytest.raises(quota.Pause):
        evaluate.Groq(client, quota.Ledger(db, quota.Limits())).post([item()], False)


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


def test_reported_headroom_and_daily_retry_reserve(db):
    ledger = quota.Ledger(db, quota.Limits())
    rid = ledger.reserve(1200)
    ledger.finish(rid, 200, {"x-ratelimit-remaining-requests": "5"}, 130)
    assert db.execute("select tokens from requests").fetchone() == (130,)
    with pytest.raises(quota.Pause):
        ledger.reserve(100)
    ledger.reserve(100, retry=True)


def test_success_and_quota_interruption_preserve_previous_grades(db):
    client = Mock()
    client.post.side_effect = [
        httpx.Response(
            200,
            json=dict(
                model=grading.MODEL,
                usage={"total_tokens": 52},
                choices=[
                    dict(
                        finish_reason="stop",
                        message=dict(content=json.dumps(dict(results=[grade()]))),
                    )
                ],
            ),
        ),
        httpx.Response(429, headers={"retry-after": "800"}),
    ]
    session = evaluate.Session(db, evaluate.Groq(client, quota.Ledger(db, quota.Limits())), Mock())
    with pytest.raises(quota.Pause):
        session.execute([item(), item("b")], 1)
    assert session.collect([item()]) == {"D001": grade()}
    assert client.post.call_count == 2


def test_human_missing_is_not_inferred(tmp_path):
    from evals.reliability.calibrate import human

    f = tmp_path / "sheet.csv"
    f.write_text("id,human_supported_yes_no,human_label\nD001,,\nD003,yes,C\n")
    assert human(f) == ({"D003": "C"}, {"D003": 1})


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


def test_local_cli_persists_an_individual_result(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(evaluate.run, "configure", lambda folder: None)
    monkeypatch.setattr(evaluate, "samples", lambda cfg, name: [item()])
    provider = SimpleNamespace(
        identity=("ollama", "fake"), post=Mock(return_value={"D001": grade()})
    )
    monkeypatch.setattr(evaluate, "Local", lambda cfg: provider)
    monkeypatch.setattr(sys, "argv", ["evaluate", "candidate", "--pilot", "--execute"])
    evaluate.main()
    evaluate.main()
    provider.post.assert_called_once()
    for path in tmp_path.glob("*.json"):
        assert json.loads(path.read_text())["results"]["quality"]["D001"] == grade()


def test_units_reject_unrecognized_database(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "OUT", tmp_path)
    (tmp_path / "extract.db").write_text("unverified private input")
    with pytest.raises(ValueError, match="Unknown"):
        data.saved("units")
