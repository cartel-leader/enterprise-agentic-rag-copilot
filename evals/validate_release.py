"""Sequential graph evaluation and paired verifier study. No remote services."""

import argparse
import json
import os
import resource
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import httpx

from evals import metrics, run
from evals.dataset import ROOT, load_cases, load_spans


def evaluate(name, mode):
    from evals import reserved

    study = mode == "control"
    final = mode == "reserved"
    if final:
        cases, spans, quotes, texts = reserved.load()
    else:
        cases, spans, texts = load_cases(), load_spans(), {}
        quotes = {
            k: text
            for k, v in spans.items()
            if (text := (ROOT.parent / v.source).read_bytes().decode()[v.start : v.end])
        }

    with tempfile.TemporaryDirectory() as tmp:
        run.configure(Path(tmp))
        os.environ.update(
            OLLAMA_MODEL="qwen3:4b",
            CHUNK_SIZE="450",
            VERIFY_SELECTION="false",
            EVIDENCE_CHECKS=str(not study),
        )
        run.get_settings.cache_clear()
        cfg = run.get_settings()
        from app.rag.providers import Inference
        from app.rag.selection import Verdict, verify_prompt

        spec = run.fingerprint(cfg, "reserved" if final else "dev", cases)
        spec["verify_selection"] = cfg.verify_selection
        spec["files"]["evals/metrics.py"] = run.digest(Path(metrics.__file__))
        for source in [Path(__file__), Path(reserved.__file__)]:
            spec["files"][str(source.relative_to(ROOT.parent))] = run.digest(source)
        if final:
            for source in [reserved.FOLDER / "questions.tsv", *reserved.FOLDER.glob("*.md")]:
                spec["files"][str(source.relative_to(ROOT.parent))] = run.digest(source)
        path = ROOT / "results" / name
        path.parent.mkdir(exist_ok=True)
        with closing(run.connect(path.with_suffix(".db"), spec)) as db:
            extra = reserved.documents(cfg) if final else []
            run.execute(db, cfg, cases, extra)
            rows = {k: json.loads(v) for k, v in db.execute("select id,data from predictions")}
            facts = metrics.indexed_facts(spans, run.chunks(cfg) + extra, texts)

            def save(label, results):
                records = [
                    dict(
                        id=c.id,
                        kind=c.kind,
                        prediction=results[c.id],
                        scores=metrics.score(c, results[c.id], facts),
                    )
                    for c in cases
                ]
                for case, record in zip(cases, records, strict=True):
                    if case.evidence:
                        answer = record["prediction"]["answer"] or ""
                        record["scores"]["all_quotes"] = int(
                            all(quotes[k] in answer for k in case.evidence)
                        )
                summary = metrics.summarize(records)
                summary["peak_process_bytes"] = resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
                with httpx.Client(trust_env=False) as client:
                    summary["model_bytes"] = {
                        m["name"]: m["size"]
                        for m in client.get(cfg.ollama_base_url + "/api/ps").json()["models"]
                    }
                (path.parent / (name + label + ".json")).write_text(
                    json.dumps(dict(spec=spec, summary=summary, records=records), indent=2)
                )

            save("", rows)
            if study:
                llm = Inference(cfg)
                checked = dict(rows)
                for c in cases:
                    r = rows[c.id]
                    if r["source"] != "private_kb":
                        continue
                    v, calls = llm.invoke(
                        "verify_selection", verify_prompt(c.question, r["answer"]), Verdict
                    )
                    checked[c.id] = dict(
                        r,
                        calls=r["calls"] + calls,
                        problem=v.problem,
                        latency_ms=r["latency_ms"] + sum(i["latency_ms"] for i in calls),
                    )
                    if v.problem != "none":
                        checked[c.id].update(
                            source="insufficient_evidence", citations=[], answer=None
                        )
                    print(c.id, v.problem, flush=True)
                save("_verified", checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["control", "dev", "reserved"])
    parser.add_argument("name")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Choose a simple local run name")
    evaluate(args.name, args.mode)
