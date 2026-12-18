import json
from contextlib import closing
from unittest.mock import Mock

import pytest
from fakes.providers import ScriptedModel
from fakes.retrieval import hit

from app.core.exceptions import InvalidModelOutput
from app.rag import providers, vectorstore, workflow
from app.rag.providers import Inference, Reply
from evals import judge, report, run
from evals.dataset import load_cases

KB = '{"route":"kb"}'
GOOD = '{"grade":"good"}'
ANSWER = '{"answer":"14 characters","evidence_ids":["E1"]}'


def graph(cfg, replies, hits):
    return workflow.build_graph(
        Inference(cfg, ScriptedModel(replies)), settings=cfg, retriever=Mock(side_effect=hits)
    )


def test_predictions_exclude_labels_and_capture_all_rounds(offline_settings):
    replies = [KB, '{"grade":"weak"}', "password policy", GOOD, ANSWER]
    service = graph(offline_settings, replies, [[hit("a")], [hit("b")]])
    row = run.predict(service, "minimum length?")
    assert [hits[0]["id"] for hits in row["searches"]] == ["a-1", "b-1"]
    assert row["citations"] == ["b-1"] and len(row["calls"]) == 5
    assert row["attempts"] == ["minimum length?", "password policy"]
    assert not row["error"] and row["latency_ms"] > 0


def test_prediction_error_includes_earlier_nodes_and_failed_retries(offline_settings):
    service = graph(offline_settings, [KB, Reply("bad", 4, 1), Reply("invalid", 8, 1)], [[hit()]])
    row = run.predict(service, "password?")
    assert row["error"] == "InvalidModelOutput" and row["source"] is None
    assert [c["input_tokens"] for c in row["calls"]] == [None, 4, 8]
    assert len(row["searches"]) == 1 and "invalid" not in str(row["answer"])


def test_resume_never_replays_a_saved_case_or_accepts_drift(tmp_path):
    cases = load_cases()[:2]
    path = tmp_path / "run.db"
    spec = {"cases": [c.id for c in cases], "k": 4}
    service = Mock()
    service.stream.side_effect = [
        [{"insufficient": {"source_used": "insufficient_evidence"}}],
        KeyboardInterrupt(),
    ]
    with closing(run.connect(path, spec)) as db, pytest.raises(KeyboardInterrupt):
        run.collect(db, service, cases)
    service.stream.side_effect = [[{"insufficient": {"source_used": "insufficient_evidence"}}]]
    with closing(run.connect(path, spec)) as db:
        run.collect(db, service, cases)
        assert db.execute("SELECT count(*) FROM predictions").fetchone() == (2,)
    assert service.stream.call_count == 3
    assert service.stream.call_args.args[0]["question"] == cases[1].question
    assert set(service.stream.call_args.args[0]) == {"question", "trace_id"}
    with pytest.raises(ValueError, match="fingerprint"):
        run.connect(path, {**spec, "k": 8})


def test_incomplete_or_different_inputs_cannot_be_reported(tmp_path):
    spec = dict(split="dev", cases=["D001"], files={})
    with closing(run.connect(tmp_path / "test.db", spec)) as db:
        with pytest.raises(ValueError, match="Incomplete run"):
            report.read_run(db, False)
    with closing(run.connect(tmp_path / "other.db", {**spec, "files": {"uv.lock": "bad"}})) as db:
        with pytest.raises(ValueError, match="Source changed"):
            report.read_run(db, False)


@pytest.mark.parametrize("ids,citations", [(["wrong"], []), (["a", "a"], []), (["a"], ["b"])])
def test_unknown_duplicates_and_unretrieved_citations_fail(ids, citations):
    rows = {"D001": {"searches": [[{"id": i} for i in ids]], "citations": citations}}
    with pytest.raises(ValueError):
        report.validate_predictions(rows, {"a": 1, "b": 2}, 4)


def test_offline_end_to_end_scoring_and_grade_cache(
    local_settings, embeddings, monkeypatch, tmp_path
):
    cfg = local_settings
    cases = load_cases()[:1]
    monkeypatch.setattr(run, "model_info", lambda _: {"digest": "test"})
    monkeypatch.setattr(vectorstore, "get_settings", lambda: cfg)
    monkeypatch.setattr(vectorstore, "load_embeddings", lambda _: embeddings)
    model = ScriptedModel([KB, GOOD, ANSWER])
    monkeypatch.setattr(providers, "Ollama", lambda _: model)
    spec = run.fingerprint(cfg, "dev", cases)
    with closing(run.connect(tmp_path / "result.db", spec)) as db:
        run.execute(db, cfg, cases)
        first = report.generate(db, cfg)
        assert first["overall"]["n"] == 1 and first["chunks"] == 20
        assert first["overall"]["model_usage"]["attempts"] == 3
        assert "answer_correctness" not in first["overall"]["metrics"]
        assert all(cases[0].reference not in c.args[0] for c in model.complete.call_args_list)
        evaluator = ScriptedModel(
            [
                '{"supported_by":[[1]]}',
                '{"relevant":true,"correct":false}',
            ]
        )
        monkeypatch.setattr(providers, "Ollama", lambda _: evaluator)
        judged = report.generate(db, cfg, use_judge=True)
        assert report.generate(db, cfg, use_judge=True) == judged
        assert evaluator.complete.call_count == 2
        assert "reference" not in evaluator.complete.call_args_list[0].args[0]
        assert cases[0].reference in evaluator.complete.call_args_list[1].args[0]
        scores = judged["records"][0]["scores"]
        assert scores["faithfulness"] == 1 and scores["citation_precision"] == 1
        assert scores["answer_correctness"] == 0 and scores["answer_relevance"] == 1
        assert judged["overall"]["judge_usage"]["attempts"] == 2
        assert judged["overall"]["model_usage"] == first["overall"]["model_usage"]
        json.dumps(judged, allow_nan=False)


def test_bad_judge_is_missing_not_a_zero():
    llm = Mock()
    support = judge.Support(supported_by=[[9]])
    llm.invoke.side_effect = [(support, []), InvalidModelOutput("hidden")]
    row = dict(searches=[[{"id": "a"}]], answer="14", citations=["a"])
    grade = judge.grade(load_cases()[0], row, {"a": Mock(page_content="one")}, llm)
    assert grade["scores"] == {}
    assert grade["errors"] == {"support": "InvalidPassageIndex", "quality": "InvalidModelOutput"}


def test_report_requires_separate_holdout_opt_in(tmp_path):
    spec = dict(split="holdout", cases=[], files={})
    with closing(run.connect(tmp_path / "holdout.db", spec)) as db:
        with pytest.raises(PermissionError, match="holdout"):
            report.read_run(db, False)


def test_evaluation_isolates_local_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(run.os, "environ", run.os.environ.copy())
    monkeypatch.setattr(run.Settings, "model_config", run.Settings.model_config.copy())
    monkeypatch.setenv("LLM_PROVIDER", "invalid")
    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")
    monkeypatch.setenv("WEB_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    try:
        cfg = run.configure(tmp_path)
        assert cfg.llm_provider == "ollama" and cfg.vector_backend == "qdrant"
        assert not cfg.web_enabled and not cfg.langfuse_enabled
        assert run.os.environ["LANGSMITH_TRACING"] == "false"
        assert run.Settings.model_config["env_file"] is None
        assert str(cfg.qdrant_path) == str(tmp_path / "vectors")
    finally:
        run.get_settings.cache_clear()


def test_judge_cannot_invent_answer_sentences():
    llm = Mock()
    row = dict(searches=[[{"id": "a"}]], answer="14 characters. Extra claim.", citations=["a"])
    docs = {"a": Mock(page_content="14 characters")}
    quality = judge.AnswerGrade(relevant=True, correct=False)
    llm.invoke.side_effect = [(judge.Support(supported_by=[[1], [], [1]]), []), (quality, [])]
    grade = judge.grade(load_cases()[0], row, docs, llm)
    assert grade["errors"] == {"support": "SentenceCountMismatch"}
    assert "faithfulness" not in grade["scores"]
    llm.invoke.side_effect = [(judge.Support(supported_by=[[1], []]), []), (quality, [])]
    grade = judge.grade(load_cases()[0], row, docs, llm)
    assert grade["scores"]["faithfulness"] == 0.5
    assert [c["claim"] for c in grade["claims"]] == ["14 characters.", "Extra claim."]


def test_fixture_only_runs_after_weak_allowlisted_branch(offline_settings, monkeypatch):
    from types import SimpleNamespace

    from evals.ablate import web_probe

    cases = load_cases()
    weak = dict(source="insufficient_evidence", searches=[[{"id": "a", "score": 0.8}]])
    baseline = {c.id: weak for c in cases}
    baseline[cases[-1].id] = {"source": "private_kb"}
    model = ScriptedModel([GOOD, ANSWER])
    monkeypatch.setattr(providers, "Ollama", lambda _: model)
    result = web_probe(
        offline_settings, cases, baseline, {"a": SimpleNamespace(page_content="private")}
    )
    assert result == {"eligible": 2, "requests": 1, "outcomes": {"D059": "web_search"}}
    assert model.complete.call_count == 2
    assert all("private" not in args.args[0] for args in model.complete.call_args_list)
