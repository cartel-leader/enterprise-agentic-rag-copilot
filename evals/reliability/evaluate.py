"""Dry by default. All live inputs come from pinned fictional predictions."""

import argparse
import inspect
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

import httpx

from app.rag.providers import Inference
from evals import run
from evals.reliability.data import OUT, key
from evals.reliability.grading import MODEL, PROMPTS, body, cache_key, samples, validated
from evals.reliability.quota import Ledger, Limits, Pause

PILOT = ("D001", "D012", "D018", "D035", "D045", "D055")


def estimate(group):
    # Conservative UTF-8 byte allowance plus chat overhead and completion cap.
    request = body(group)
    return len(json.dumps(request).encode()) + 128 + request["max_completion_tokens"]


def groups(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def plan(items, batch):
    quality = [i for i in items if i.kind == "quality"]
    pilot = [i for i in quality if i.id in PILOT] if batch == 2 else []
    if len(pilot) != 6:
        pilot = []
        batch = 1
    other = [i for i in quality if i not in pilot]
    support = [i for i in items if i.kind == "support"]
    return pilot, other, support, batch


def budget(items, batch):
    pilot, other, support, size = plan(items, batch)
    requests = [*groups(pilot, 1), *groups(pilot, 2), *groups(other, size), *groups(support, 1)]
    return dict(
        attempts=len(requests),
        singles=len(items),
        token_reservation_sum=sum(map(estimate, requests)),
        largest=max(map(estimate, requests), default=0),
        retry_allowance=6,
    )


class Groq:
    identity = ("groq", MODEL, "strict-v1")

    def __init__(self, client, ledger):
        self.client = client
        self.ledger = ledger

    def post(self, group, retry):
        rid = self.ledger.reserve(estimate(group), retry)
        try:
            response = self.client.post("chat/completions", json=body(group))
        except httpx.HTTPError:
            self.ledger.finish(rid, "network", {})
            return {}
        try:
            data = response.json()
            used = data["usage"]["total_tokens"]
            if type(used) is not int or used <= 0:
                used = None
        except (ValueError, TypeError, KeyError):
            used = None
        self.ledger.finish(rid, response.status_code, response.headers, used)
        if response.status_code in (408, 429) or response.status_code >= 500:
            return {}
        if response.status_code != 200:
            raise Pause(f"Groq returned HTTP {response.status_code}. Check access and plan.")
        try:
            result = response.json()
            if result["model"] != MODEL:
                raise Pause("Unexpected judge model")
            first = result["choices"][0]
            if first["finish_reason"] != "stop":
                return {}
            return validated(first["message"]["content"], group)
        except (ValueError, KeyError, IndexError, TypeError):
            return {}


class Local:
    def __init__(self, cfg):
        self.identity = (
            "ollama",
            cfg.ollama_model,
            run.model_info(cfg),
            key(inspect.getsource(Local.post)),
        )
        self.llm = Inference(cfg.model_copy(update={"llm_retries": 0}))

    def post(self, group, retry):
        from typing import Literal

        from pydantic import Field, create_model

        from app.core.exceptions import ProviderError
        from evals.reliability.grading import Quality, Support

        (item,) = group
        prompt = PROMPTS[item.kind] + "\n" + json.dumps(item.payload)
        fields = {"id": (Literal[item.id], ...)}
        if item.kind == "support":
            count = len(item.payload["sentences"])
            fields["links"] = (list[list[int]], Field(min_length=count, max_length=count))
        shape = create_model(
            "Decision", __base__=Quality if item.kind == "quality" else Support, **fields
        )
        try:
            value, _ = self.llm.invoke("review", prompt, shape)
        except ProviderError:
            return {}
        return validated(json.dumps({"results": [value.model_dump()]}), group)


class Session:
    def __init__(self, db, provider, sleep=time.sleep):
        self.db, self.provider, self.sleep = db, provider, sleep
        self.stats = {"attempted_samples": 0, "failed_samples": 0}
        db.executescript("""
        CREATE TABLE IF NOT EXISTS grades (signature TEXT PRIMARY KEY, grade TEXT);
        CREATE TABLE IF NOT EXISTS attempts (signature TEXT, valid INTEGER);
        """)

    def collect(self, group, retry=0, mode="single"):
        found = {}
        todo = []
        batch_id = mode if mode == "single" else key([mode, [x.signature for x in group]])
        for item in group:
            sig = cache_key(item, self.provider.identity, batch_id)
            cached = self.db.execute(
                "SELECT grade FROM grades WHERE signature=?", (sig,)
            ).fetchone()
            if not cached and mode == "paired":
                cached = self.db.execute(
                    "SELECT grade FROM grades WHERE signature=?",
                    (cache_key(item, self.provider.identity, "single"),),
                ).fetchone()
            if cached:
                found[item.id] = json.loads(cached[0])
            else:
                failures = self.db.execute(
                    "SELECT count(*) FROM attempts WHERE signature=? AND valid=0", (sig,)
                ).fetchone()[0]
                if failures < 3:
                    todo.append(item)
        if not todo:
            return found
        if mode == "pilot" and len(todo) != 2:
            # A partial pair cannot establish equivalence.
            return found
        if mode == "paired" and len(todo) == 1:
            found.update(self.collect(todo, retry))
            return found
        values = self.provider.post(todo, retry > 0)
        self.stats["attempted_samples"] += len(todo)
        self.stats["failed_samples"] += len(todo) - len(values)
        with self.db:
            for i in todo:
                sig = cache_key(i, self.provider.identity, batch_id)
                self.db.execute("INSERT INTO attempts VALUES (?,?)", (sig, int(i.id in values)))
                if i.id in values:
                    self.db.execute(
                        "INSERT OR IGNORE INTO grades VALUES (?,?)", (sig, json.dumps(values[i.id]))
                    )
                    found[i.id] = values[i.id]
        if retry < 2 and mode != "pilot":
            for item in todo:
                if item.id not in values:
                    self.sleep(2**retry)
                    found.update(self.collect([item], retry + 1))
        return found

    def execute(self, items, batch):
        pilot, other, support, size = plan(items, batch)
        results = {"quality": {}, "support": {}}
        quality = results["quality"]
        for item in pilot:
            quality.update(self.collect([item]))
        if pilot:
            paired = {}
            for pair in groups(pilot, 2):
                paired.update(self.collect(pair, mode="pilot"))
            if len(paired) != 6 or paired != quality:
                size = 1
        self.pilot_agreement = (
            sum(paired.get(i.id) == quality.get(i.id) and i.id in paired for i in pilot)
            if pilot
            else None
        )
        for group in groups(other, size):
            quality.update(self.collect(group, mode="paired" if len(group) == 2 else "single"))
        for item in support:
            results["support"].update(self.collect([item]))
        return dict(
            results=results,
            batch=size,
            identity=self.provider.identity,
            pilot_agree=self.pilot_agreement,
        )


def account():
    try:
        limits = Limits(*(int(os.environ["GROQ_FREE_" + k]) for k in ("RPM", "RPD", "TPM", "TPD")))
    except (KeyError, ValueError):
        raise Pause("Confirm organization free limits first") from None
    if os.environ.get("GROQ_FREE_ONLY") != "yes" or not os.environ.get("GROQ_JUDGE_API_KEY"):
        raise Pause("Missing free-only confirmation or separate judge credential")
    return limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=["candidate", "baseline", "simple", "units"])
    parser.add_argument("--provider", choices=["ollama", "groq"], default="ollama")
    parser.add_argument("--batch", type=int, choices=[1, 2], default=1)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Local six-item quality smoke test")
    args = parser.parse_args()
    if args.provider == "ollama" and args.batch != 1:
        parser.error("Ollama uses individual decisions")
    if args.pilot and (args.provider != "ollama" or args.system != "candidate"):
        parser.error("The smoke test runs only on the local candidate")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = run.configure(Path(tmp))
        items = list(samples(cfg, args.system))
        if args.pilot:
            items = [i for i in items if i.kind == "quality" and i.id in PILOT]
        print(
            args.system,
            args.provider,
            budget(items, args.batch) if not args.pilot else {"requests": len(items)},
            flush=True,
        )
        if not args.execute:
            return
        OUT.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(OUT / "reviews.db")) as db:
            if args.provider == "groq":
                limits = account()
                with httpx.Client(
                    base_url="https://api.groq.com/openai/v1/",
                    trust_env=False,
                    follow_redirects=False,
                    timeout=60,
                    headers={"Authorization": "Bearer " + os.environ["GROQ_JUDGE_API_KEY"]},
                ) as client:
                    try:
                        available = client.get("models")
                        if available.status_code != 200 or not any(
                            d["id"] == MODEL and d.get("active", True)
                            for d in available.json()["data"]
                        ):
                            raise Pause("Model unavailable on this account")
                    except (httpx.HTTPError, ValueError, KeyError, TypeError):
                        raise Pause("Cannot verify model availability") from None
                    session = Session(db, Groq(client, Ledger(db, limits)))
                    report = session.execute(items, args.batch)
            else:
                session = Session(db, Local(cfg))
                report = session.execute(items, args.batch)
            report["session_attempts"] = session.stats
            report["rubric"] = run.digest(Path(__file__).with_name("RUBRIC.md"))
            report["request_set"] = key([i.signature for i in items])
            report["expected"] = len(items) if args.pilot else len(items) // 2
            report["pilot_only"] = args.pilot
            report["system"] = args.system
            dest = OUT / f"{args.system}-{args.provider}-{key(report)[:12]}.json"
            dest.write_text(json.dumps(report, indent=2) + "\n")
            print(dest)


if __name__ == "__main__":
    try:
        main()
    except Pause as exc:
        raise SystemExit(f"Paused. {exc}. Saved grades will be reused.") from None
