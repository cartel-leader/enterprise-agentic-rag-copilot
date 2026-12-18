import json
import shutil
from collections import Counter
from hashlib import sha256

import pytest
from pydantic import ValidationError

from evals import dataset
from scripts.validate_dataset import check_chunking, check_coverage

pytestmark = pytest.mark.usefixtures("block_network")


def test_v1_distribution_and_integrity():
    spans = dataset.validate_release()
    dev = dataset.load_cases()
    holdout = dataset.load_cases("holdout", allow_holdout=True)
    assert (len(dev), len(holdout), len(spans)) == (60, 40, 114)
    cases = dev + holdout
    assert Counter(c.expected_source for c in cases) == {
        "private_kb": 76,
        "insufficient_evidence": 22,
        "direct": 2,
    }
    assert sum(c.kind == "multi_document" for c in cases) == 16
    assert sum(bool(c.hard_negatives) for c in cases) == 12
    assert sum(c.web_eligible for c in cases) == 2
    assert all(c.expected_source == "insufficient_evidence" for c in cases if c.web_eligible)


@pytest.mark.parametrize(
    "strategy,size,overlap", [("recursive", 900, 120), ("section", 900, 120), ("recursive", 180, 0)]
)
def test_every_quote_survives_rechunking(strategy, size, overlap):
    check_chunking(dataset.load_spans(), strategy, size, overlap)


def test_holdout_requires_deliberate_access():
    with pytest.raises(PermissionError):
        dataset.load_cases("holdout")
    with pytest.raises(PermissionError):
        dataset.load_cases("holdout", allow_holdout="false")
    with pytest.raises(ValueError, match="Unknown split"):
        dataset.load_cases("../holdout")


@pytest.fixture
def copy_release(tmp_path, monkeypatch):
    folder = tmp_path / "evals"
    folder.mkdir()
    for f in ("dev.jsonl", "holdout.jsonl", "evidence.json", "manifest.json"):
        shutil.copyfile(dataset.ROOT / f, folder / f)
    shutil.copytree(dataset.KB, tmp_path / "sample_kb")
    monkeypatch.setattr(dataset, "ROOT", folder)
    monkeypatch.setattr(dataset, "KB", tmp_path / "sample_kb")
    return folder


def test_dev_loading_does_not_open_holdout(copy_release):
    (copy_release / "holdout.jsonl").unlink()
    assert len(dataset.load_cases()) == 60


@pytest.mark.parametrize(
    "file", ["dev.jsonl", "holdout.jsonl", "evidence.json", "company_handbook.md"]
)
def test_reject_unversioned_edits(copy_release, file):
    path = (dataset.KB if file.endswith(".md") else copy_release) / file
    with path.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="checksum"):
        dataset.validate_release()


@pytest.mark.parametrize("name", ["new.md", "extra.txt"])
def test_reject_new_unreviewed_source(copy_release, name):
    (dataset.KB / name).write_text("New policy")
    with pytest.raises(ValueError, match="partitions"):
        dataset.load_cases()


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("question", "What's the shortest password Aurevix will accept!!!", "normalized question"),
        ("id", "D001", "Duplicate"),
        ("evidence", ["storage_recovery.trash"], "out-of-split"),
        ("evidence", ["missing.fact"], "unknown"),
        ("kind", "multi_document", "multi-document"),
        ("hard_negatives", ["company_handbook.password_reset"], "conflicting"),
    ],
)
def test_bad_labels_rejected_even_if_rehashed(copy_release, field, value, error):
    path = copy_release / "dev.jsonl"
    lines = path.read_text().splitlines()
    item = json.loads(lines[1])
    item[field] = value
    lines[1] = json.dumps(item)
    path.write_text("\n".join(lines) + "\n")
    manifest = copy_release / "manifest.json"
    spec = json.loads(manifest.read_bytes())
    spec["splits"]["dev"]["sha256"] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=error):
        dataset.validate_release()


@pytest.mark.parametrize(
    "changes",
    [
        {"web_eligible": True},
        {"route": "direct"},
        {"evidence": []},
        {"reference": None},
        {"question": "Hi"},
        {"question": "How do I update Google Chrome?"},
        {"unexpected": True},
    ],
)
def test_inconsistent_case_rejected(changes):
    record = dataset.load_cases()[0].model_dump()
    with pytest.raises(ValidationError):
        dataset.Case.model_validate({**record, **changes})


@pytest.mark.parametrize(
    "content", [b"## Topic\nabsent", b"## Topic\nword word", b"## Other\nword"]
)
def test_missing_duplicate_or_moved_quote(content):
    fact = dataset.Fact(source="sample.md", section="Topic", quote="word")
    with pytest.raises(ValueError):
        dataset.locate(fact, content)


def test_only_matching_source_versions_can_supply_complete_evidence():
    span = dataset.Span("example.md", "v1", 0, 7)
    left = dict(source="example.md", document_version="v1", start_index=0, end_index=3)
    right = {**left, "start_index": 4, "end_index": 7}
    assert not check_coverage(span, [right, left], "abc def")
    with pytest.raises(ValueError, match="Missing evidence"):
        check_coverage(span, [left, right], "abcXdef")
    for bad in ({"document_version": "v2"}, {"source": "other.md"}):
        with pytest.raises(ValueError, match="Missing evidence"):
            check_coverage(span, [left, {**right, **bad}], "abc def")


def test_reject_identifier_without_contrast():
    case = next(c for c in dataset.load_cases() if c.kind == "identifier")
    with pytest.raises(ValidationError, match="contrasting fact"):
        dataset.Case.model_validate({**case.model_dump(), "hard_negatives": ()})


def test_reject_duplicate_metadata_key(copy_release):
    path = copy_release / "manifest.json"
    path.write_text('{"version":"1.0.0",' + path.read_text()[1:])
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        dataset.load_cases()


def test_validator_can_inspect_only_development_cases(monkeypatch, capsys):
    from scripts import validate_dataset

    monkeypatch.setattr("sys.argv", ["validate_dataset", "--inspect-dev", "D017"])
    validate_dataset.main()
    out = capsys.readouterr().out
    assert "required identity_recovery.id_214" in out
    assert "distractor identity_recovery.id_241" in out
    monkeypatch.setattr("sys.argv", ["validate_dataset", "--inspect-dev", "H001"])
    with pytest.raises(SystemExit):
        validate_dataset.main()
