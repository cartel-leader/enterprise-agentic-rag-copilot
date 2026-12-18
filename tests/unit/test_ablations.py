from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.core.exceptions import ProviderTimeout
from evals import ablate, guard, ranking


def test_bm25_keeps_error_codes_and_ignores_absent_terms():
    index = ranking.BM25({"x": "VPN NS-401 sign in", "y": "VPN NS-410 device sync"})
    assert index.search("ns-410") == ["y"]
    assert index.search("NS-411") == []
    assert index.search("VPN NS-401", 1) == ["x"]


def test_rrf_scores_each_list_once_and_ignores_scale():
    assert ranking.fuse(["a", "a", "b"], ["b", "c"]) == ["b", "a", "c"]
    assert ranking.fuse([], ["d"]) == ["d"]


def test_hop_uses_first_passage_and_never_recurses():
    search = Mock(return_value=["b", "a"])
    docs = {"a": "An outage requires a Beacon room."}
    assert ranking.hop("outage", ["a"], docs, search) == (["a"], False)
    assert ranking.hop("outage and who gets notified?", ["a"], docs, search) == (["a", "b"], True)
    search.assert_called_once()
    assert "Beacon" in search.call_args.args[0]
    assert ranking.hop("outage", [], docs, search) == ([], False)


def test_rerank_only_orders_available_candidates():
    model = Mock()
    model.predict.return_value = [-1, 2]
    assert ranking.rerank("q", ["a", "b"], {"a": "A", "b": "B", "c": "C"}, model) == ["b", "a"]
    assert model.predict.call_args.args[0] == [("q", "A"), ("q", "B")]


def prediction():
    return dict(
        answer="Supported. Another claim.",
        citations=["a"],
        error=None,
        source="private_kb",
        latency_ms=10,
        nodes=["retrieve_kb", "generate_from_kb"],
        searches=[[{"id": "a"}]],
        calls=[{"node": "generate_from_kb"}],
    )


@pytest.mark.parametrize(
    "flags,status,answer",
    [
        ([True, False], "trimmed", "Supported."),
        ([False, False], "rejected", None),
        ([True], "invalid_count", None),
        ([True, True], "accepted", "Supported. Another claim."),
    ],
)
def test_verification_is_bounded_and_only_sees_cited_text(flags, status, answer):
    llm = Mock()
    llm.invoke.return_value = (
        guard.check_schema(len(flags))(**{f"s{i + 1}": v for i, v in enumerate(flags)}),
        [],
    )
    row = prediction()
    result = guard.verify(
        "q",
        row,
        {"a": SimpleNamespace(page_content="cited"), "b": SimpleNamespace(page_content="hidden")},
        llm,
    )
    llm.invoke.assert_called_once()
    assert "hidden" not in llm.invoke.call_args.args[1]
    assert result["verification"] == status and result["answer"] == answer
    assert result["citations"] == (["a"] if answer else [])
    assert row == prediction()


def test_error_not_counted_as_refusal_and_greeting_skips_model():
    llm = Mock()
    llm.invoke.side_effect = ProviderTimeout("late")
    docs = {"a": SimpleNamespace(page_content="a")}
    result = guard.verify("q", prediction(), docs, llm)
    assert result["error"] == "ProviderTimeout" and result["source"] is None
    direct = guard.greet("Thanks!", prediction())
    assert guard.verify("Thanks!", direct, docs, llm)["source"] == "direct"
    llm.invoke.assert_called_once()


def test_replays_keep_shared_prefix_and_drop_disabled_calls():
    plain = prediction()
    old = dict(plain, route="kb", attempts=["q", "rewritten"], searches=[*plain["searches"], []])
    old["nodes"] = [
        "route_question",
        "retrieve_kb",
        "grade_kb",
        "rewrite_query",
        "retrieve_kb",
        "grade_kb",
        "generate_from_kb",
    ]
    old["calls"] = [{"node": node} for node in old["nodes"] if node != "retrieve_kb"]
    stopped = ablate.no_rewrite(old)
    assert stopped["source"] == "insufficient_evidence" and len(stopped["calls"]) == 2
    assert stopped["searches"] == plain["searches"] and not stopped["citations"]
    assert ablate.no_grade(old, plain)["calls"] == [{"node": "route_question"}, *plain["calls"]]
    with pytest.raises(ValueError, match="Different"):
        ablate.no_grade(old, dict(plain, searches=[[]]))


def test_candidate_checks_codes_before_and_after_generation():
    from app.rag.state import GroundedAnswer
    from evals.candidate import Candidate
    from evals.run import predict

    doc = SimpleNamespace(
        id="a",
        page_content="NS-410 is stale.",
        metadata={"document_id": "doc", "source": "test.md"},
    )
    llm, store = Mock(), Mock()
    store.similarity_search.return_value = [doc]
    agent = Candidate(store, {"a": doc}, llm)
    assert predict(agent, "Thanks!")["source"] == "direct"
    store.similarity_search.assert_not_called()
    assert predict(agent, "NS-401?")["source"] == "insufficient_evidence"
    llm.invoke.assert_not_called()
    llm.invoke.return_value = GroundedAnswer(answer="NS-401", evidence_ids=["E1"]), []
    rejected = predict(agent, "NS-410?")
    assert not rejected["citations"] and rejected["nodes"][-1] == "unsupported_code"
    llm.invoke.return_value = GroundedAnswer(answer="NS-410 is stale.", evidence_ids=["E1"]), []
    assert predict(agent, "NS-410?")["citations"] == ["a"]


def test_verifier_schema_rejects_extra_and_coerced_fields():
    from pydantic import ValidationError

    schema = guard.check_schema(1)
    for data in ({"s1": "yes"}, {"s1": True, "s2": False}, {}):
        with pytest.raises(ValidationError):
            schema.model_validate(data)


def test_grade_off_reuses_identical_accepted_generation():
    row = dict(
        prediction(),
        route="kb",
        nodes=["route_question", "grade_kb", "generate_from_kb"],
        calls=[{"node": "route_question"}, {"node": "grade_kb"}, {"node": "generate_from_kb"}],
    )
    result = ablate.no_grade(row, dict(prediction(), answer="Different sample"))
    assert result["answer"] == row["answer"]
    assert [c["node"] for c in result["calls"]] == ["route_question", "generate_from_kb"]
    assert "grade_kb" not in result["nodes"]
    assert ablate.no_rewrite(row) is row


def test_reference_grading_only_for_novel_eligible_answers():
    from evals.judge import AnswerGrade

    case = SimpleNamespace(id="x", evidence=["a"], question="Q", reference="A")
    llm = Mock()
    llm.invoke.return_value = AnswerGrade(relevant=True, correct=False), []
    cache = {}
    for _ in range(2):
        assert ablate.quality(case, prediction(), cache, llm) == 0
    assert ablate.quality(case, guard.refuse(prediction()), cache, llm) == 0
    assert ablate.quality(case, dict(prediction(), error="timeout"), cache, llm) is None
    assert ablate.quality(SimpleNamespace(evidence=[]), prediction(), cache, llm) is None
    llm.invoke.assert_called_once()


def test_paired_comparison_aligns_by_id_and_excludes_missing():
    from evals.summary import paired

    first = {"a": 0, "b": 1, "c": None, "d": 1, "e": 1}
    other = {"d": 1, "b": 0, "c": 1, "a": 1, "e": None}
    assert paired(first, other) == {"better": 1, "worse": 1, "same": 1}
