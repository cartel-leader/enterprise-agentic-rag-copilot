"""Compare saved dev branches, evaluating only novel outputs with local Ollama."""

import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from evals import guard, judge, metrics, report, run
from evals.dataset import ROOT, load_cases, load_spans

RESULTS = ROOT / "results"


def no_rewrite(row):
    if "rewrite_query" not in row["nodes"]:
        return row
    # The first grade was weak. With rewriting and web off, this edge ends in refusal.
    index = row["nodes"].index("rewrite_query")
    calls = next(i for i, c in enumerate(row["calls"]) if c["node"] == "rewrite_query")
    return dict(
        guard.refuse(row),
        nodes=row["nodes"][:index] + ["insufficient"],
        searches=row["searches"][:1],
        attempts=row["attempts"][:1],
        calls=row["calls"][:calls],
    )


def no_grade(row, plain):
    if row["route"] != "kb":
        return row
    if row["searches"][0] != plain["searches"][0]:
        raise ValueError("Different first retrieval")
    # Reuse unchanged generation when the baseline already accepted the first ranking.
    if "rewrite_query" not in row["nodes"] and "generate_from_kb" in row["nodes"]:
        return dict(
            row,
            nodes=[n for n in row["nodes"] if n != "grade_kb"],
            calls=[c for c in row["calls"] if c["node"] != "grade_kb"],
        )
    route = [c for c in row["calls"] if c["node"] == "route_question"]
    return dict(plain, nodes=["route_question"] + plain["nodes"], calls=route + plain["calls"])


def web_probe(cfg, cases, baseline, docs):
    from app.rag.policy import public_search
    from app.rag.retrieval import Evidence
    from app.rag.workflow import build_graph

    requests = []

    def fixture(request):
        if request["query"] not in allowed:
            raise ValueError("Unapproved request")
        requests.append(request["query"])
        return {
            "results": [{"url": "https://example.org/test", "content": allowed[request["query"]]}]
        }

    allowed = {
        public_search(c.question, True): "Synthetic help page. " + text
        for c, text in zip(
            [c for c in cases if c.web_eligible],
            [
                "Open Chrome Help and select About Google Chrome to check for updates.",
                "Check Teams service health for active incident notices.",
            ],
            strict=True,
        )
    }
    outcomes = {}
    for case in cases:
        row = baseline[case.id]
        if row["source"] != "insufficient_evidence" or not public_search(case.question, True):
            continue
        # Replay the existing weak KB branch. Only the downstream web nodes use the model.
        from app.rag.providers import Inference
        from app.rag.state import EvidenceGrade, RouteDecision

        class Replay(Inference):
            def invoke(self, node, prompt, schema=None):
                if node == "route_question":
                    return RouteDecision(route="kb"), []
                if node == "grade_kb":
                    return EvidenceGrade(grade="weak"), []
                return super().invoke(node, prompt, schema)

        def retrieve(query, hits=row["searches"][-1]):
            return [
                Evidence(h["id"], "local", docs[h["id"]].page_content, "local", i, h["score"])
                for i, h in enumerate(hits, 1)
            ]

        graph = build_graph(
            Replay(cfg),
            settings=cfg.model_copy(update={"web_enabled": True, "rewrite_enabled": False}),
            retriever=retrieve,
            web_search=fixture,
        )
        result = run.predict(graph, case.question)
        outcomes[case.id] = result["source"] or result["error"]
    return dict(eligible=len(allowed), requests=len(requests), outcomes=outcomes)


def quality(case, row, cache, llm):
    if row["error"] or not case.evidence:
        return None
    if row["source"] != "private_kb":
        return 0
    key = (case.id, row["answer"])
    if key not in cache:
        result, _ = llm.invoke(
            "quality",
            judge.QUALITY
            + json.dumps(
                dict(question=case.question, answer=row["answer"], reference=case.reference)
            ),
            judge.AnswerGrade,
        )
        cache[key] = int(result.correct)
    return cache[key]


def compare(cfg, db, spec, cases):
    from app.rag.providers import Inference

    llm = Inference(cfg)
    docs = run.chunks(cfg)
    facts = metrics.indexed_facts(load_spans(), docs)
    by_id = {d.id: d for d in docs}
    with closing(sqlite3.connect(RESULTS / "simple10.db")) as saved:
        simple_spec, _, _, plain = report.read_run(saved, False)
    data = json.loads((RESULTS / "baseline_v1.judged.json").read_text())
    original = run.fingerprint(cfg, "dev", cases)
    for source in (simple_spec, data["spec"]):
        if any(
            source[k] != spec[k]
            for k in ("config", "model", "cases", "split", "python", "platform")
        ):
            raise ValueError("Run mismatch")
        if any(source["files"].get(k) != v for k, v in original["files"].items()):
            raise ValueError("Prediction files differ")
    if data["scoring_files"]["judge.py"] != run.digest(Path(judge.__file__)):
        raise ValueError("Judge drift")
    baseline = {item["id"]: item["prediction"] for item in data["records"]}
    cache = {
        (item["id"], item["prediction"]["answer"]): item["scores"]["answer_correctness"]
        for item in data["records"]
        if "answer_correctness" in item["scores"]
    }
    variants = {}
    for i, c in enumerate(cases, 1):
        saved = db.execute("SELECT data FROM predictions WHERE id=?", (c.id,)).fetchone()
        if saved:
            rows = json.loads(saved[0])
        else:
            old, one = baseline[c.id], plain[c.id]
            if old["error"] or one["error"] or old["route"] != "kb":
                raise ValueError("Replay requires completed KB controls")
            routed = guard.greet(c.question, one)
            checked = guard.verify(c.question, routed, by_id, llm)
            strict = guard.refuse(checked) if checked.get("verification") == "trimmed" else checked
            rows = {}
            for name, row in dict(
                baseline=old,
                no_rewrite=no_rewrite(old),
                no_grade=no_grade(old, one),
                simple=one,
                routed=routed,
                verify_only=strict,
                verified=checked,
            ).items():
                scores = metrics.score(c, row, facts)
                scores["answer_correctness"] = quality(c, row, cache, llm)
                rows[name] = dict(id=c.id, prediction=row, scores=scores)
            with db:
                db.execute("INSERT INTO predictions VALUES (?,?)", (c.id, json.dumps(rows)))
            print(i, c.id, checked.get("verification"), flush=True)
        for name, item in rows.items():
            variants.setdefault(name, []).append(item)
    results = {}
    for name, records in variants.items():
        summary = metrics.summarize(records)
        if name in ("no_rewrite", "no_grade"):
            del summary["latency_ms"]
        summary["checks"] = dict(
            Counter(
                r["prediction"]["verification"]
                for r in records
                if "verification" in r["prediction"]
            )
        )
        reference = {
            "no_grade": "no_rewrite",
            "routed": "simple",
            "verify_only": "routed",
            "verified": "verify_only",
        }.get(name, "baseline")
        changes = Counter()
        for a, b in zip(variants[reference], records, strict=True):
            before, after = a["scores"]["answer_correctness"], b["scores"]["answer_correctness"]
            if before is not None and after is not None:
                changes["better" if after > before else "worse" if after < before else "same"] += 1
        summary["accuracy_pairs"] = {"against": reference, **changes}
        results[name] = summary
    return dict(results=results, web=web_probe(cfg, cases, baseline, by_id))


def main():
    cases = load_cases()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = run.configure(Path(tmp))
        spec = run.fingerprint(cfg, "dev", cases)
        for path in [
            Path(__file__),
            Path(guard.__file__),
            Path(judge.__file__),
            Path(metrics.__file__),
            ROOT / "simple.py",
            RESULTS / "baseline_v1.judged.json",
            RESULTS / "simple10.db",
        ]:
            spec["files"][str(path.relative_to(ROOT.parent))] = run.digest(path)
        with closing(run.connect(RESULTS / "ablate10.db", spec)) as db:
            result = compare(cfg, db, spec, cases)
        (RESULTS / "ablate10.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result["web"])


if __name__ == "__main__":
    main()
