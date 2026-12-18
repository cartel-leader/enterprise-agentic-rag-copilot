from types import SimpleNamespace

from evals.dataset import load_cases
from evals.metrics import (
    averages,
    gold_citations,
    percentiles,
    retrieval,
    score,
    usage,
)

# Two overlapping chunks can jointly recover a fact without counting a character twice.
FACTS = {
    "policy": ({1, 2, 3}, {"a": {1, 2}, "b": {2, 3}, "full": {1, 2, 3}}),
    "deadline": ({8}, {"time": {8}, "full": {8}}),
}
LABELS = tuple(FACTS)


def test_ranking_and_completeness():
    values = retrieval(LABELS, ["wrong", "a", "b", "time"], FACTS)
    assert values == {
        "recall": 1,
        "hit": 1,
        "all_facts": 1,
        "rr": 1 / 3,
        "context_precision": (1 / 3 + 2 / 4) / 2,
    }
    missed = retrieval(LABELS, ["a", "a", "time"], FACTS)
    assert missed["recall"] == 0.5 and missed["hit"] == 1
    assert not missed["all_facts"]
    assert missed["rr"] == 1 / 3


def test_one_chunk_can_supply_multiple_facts():
    assert all(v == 1 for v in retrieval(LABELS, ["full", "full"], FACTS).values())
    assert all(v == 0 for v in retrieval(LABELS, ["wrong", "a"], FACTS).values())
    assert all(v == 0 for v in retrieval(LABELS, [], FACTS).values())
    assert retrieval([], ["a"], FACTS) == {}


def test_gold_citations():
    assert gold_citations(LABELS, ["wrong", "a", "b"], FACTS) == {
        "citation_fact_recall": 0.5,
        "gold_citation_precision": 2 / 3,
    }
    assert gold_citations(LABELS, [], FACTS) == {
        "citation_fact_recall": 0,
        "gold_citation_precision": None,
    }
    assert gold_citations(LABELS, ["a"], FACTS)["gold_citation_precision"] == 0
    assert gold_citations([], [], FACTS) == {}


def test_rewrite_and_refusal_preserve_retrieval():
    case = SimpleNamespace(evidence=LABELS, route="kb", expected_source="private_kb")
    row = dict(
        error=None,
        route="kb",
        source="insufficient_evidence",
        citations=[],
        searches=[[{"id": "time"}], [{"id": "full"}]],
    )
    result = score(case, row, FACTS, {})
    assert result["initial_recall"] == 0.5
    assert result["final_recall"] == 1
    assert result["answer_correctness"] == 0
    assert result["false_abstention"] == 1
    assert "faithfulness" not in result
    assert "answer_correctness" not in score(case, row, FACTS)


def test_failure_is_neither_refusal_nor_wrong_route():
    cases = load_cases()
    failed = score(cases[0], {"error": "ProviderTimeout"}, {})
    assert failed == {"failure": 1}
    refused = score(cases[44], dict(error=None, source="insufficient_evidence", route="kb"), {})
    assert refused["correct_abstention"] == 1
    assert "initial_recall" not in refused
    greeting = score(cases[56], dict(error=None, source="direct", route="direct"), {})
    assert "abstention_accuracy" not in greeting
    assert averages([failed, refused, greeting])["abstention_accuracy"] == {"mean": 1, "n": 1}


def test_percentile_and_partial_usage():
    assert percentiles(list(range(100, 0, -1))) == {"p50": 50, "p95": 95}
    assert percentiles([]) == {"p50": None, "p95": None}
    tokens = usage(
        [dict(input_tokens=0, output_tokens=None), dict(input_tokens=None, output_tokens=None)]
    )
    assert tokens["input_tokens"] == {"known_sum": 0, "missing": 1}
    assert tokens["output_tokens"] == {"known_sum": None, "missing": 2}
    assert averages([{"v": None}, {"v": 0}, {"v": 1}]) == {"v": {"mean": 0.5, "n": 2}}


def test_rewrite_diagnostics_separate_retrieval_from_refusal():
    from evals.metrics import retrieval_diagnostics

    case = SimpleNamespace(evidence=LABELS, route="kb", expected_source="private_kb")
    records = []
    for first, last in [("time", "full"), ("full", "time"), ("full", "full")]:
        row = dict(
            error=None,
            route="kb",
            source="insufficient_evidence",
            citations=[],
            searches=[[{"id": first}], [{"id": last}]],
        )
        records.append({"prediction": row, "scores": score(case, row, FACTS)})
    details = retrieval_diagnostics(records)
    assert details["rewrite_recall"] == dict(improved=1, worse=1, same=1)
    assert details["final_evidence_and_outcome"]["complete/insufficient_evidence"] == 2
