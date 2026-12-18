import pytest

from scripts.benchmark_tables import ROOT, count, tables


def test_readme_matches_development_reports():
    assert tables() in (ROOT / "README.md").read_text(), "Review python -m scripts.benchmark_tables"


@pytest.mark.parametrize("metric", [{"mean": 0.5, "n": 42}, {"mean": 0.51, "n": 44}])
def test_reject_changed_sample_or_nonbinary_mean(metric):
    with pytest.raises(ValueError, match="binary metric"):
        count(metric, 44)


def test_release_results_are_complete():
    import json

    from evals import release_report, reserved
    from evals.dataset import load_cases
    from scripts.benchmark_tables import release_tables

    result = json.loads((ROOT / "evals/release.json").read_text())
    for split, cases in [("dev", load_cases()), ("reserved", reserved.load()[0])]:
        run = result[split]
        assert len(run["answers"]) == len(cases) == 60
        assert release_report.audit(run, run["grades"], cases) == run["review"]
        assert run["correct_refusals"] == sum(
            c.expected_source == "insufficient_evidence"
            and run["answers"][c.id]["source"] == "insufficient_evidence"
            for c in cases
        )
        assert run["false_refusals"] == sum(
            bool(c.evidence) and run["answers"][c.id]["source"] == "insufficient_evidence"
            for c in cases
        )
    assert release_tables() in (ROOT / "README.md").read_text()
