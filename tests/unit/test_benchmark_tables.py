import pytest

from scripts.benchmark_tables import ROOT, count, tables


def test_readme_matches_development_reports():
    assert tables() in (ROOT / "README.md").read_text(), "Review python -m scripts.benchmark_tables"


@pytest.mark.parametrize("metric", [{"mean": 0.5, "n": 42}, {"mean": 0.51, "n": 44}])
def test_reject_changed_sample_or_nonbinary_mean(metric):
    with pytest.raises(ValueError, match="binary metric"):
        count(metric, 44)
