from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import BoundedSemaphore
from time import monotonic
from uuid import uuid4

from langchain_tavily import TavilySearch
from langgraph.graph import END, START, StateGraph

from app.core import observability
from app.core.config import get_settings
from app.core.exceptions import ProviderError, ProviderTimeout
from app.rag import prompts, selection
from app.rag.citations import citations, context
from app.rag.policy import is_greeting, public_search, valid_rewrite
from app.rag.providers import Inference
from app.rag.retrieval import retrieve, web_evidence
from app.rag.state import AgentState, EvidenceGrade, GroundedAnswer, RouteDecision

# Bound outstanding blocking calls, including those still finishing after a timeout.
_workers = ThreadPoolExecutor(max_workers=4)
_slots = BoundedSemaphore(4)


def bounded(deadline, fn, *args):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ProviderTimeout("Query deadline exceeded")
    if not _slots.acquire(blocking=False):
        raise ProviderError("All inference workers are busy")
    try:
        future = _workers.submit(copy_context().run, fn, *args)
    except Exception:
        _slots.release()
        raise
    future.add_done_callback(lambda _: _slots.release())
    try:
        return future.result(timeout=remaining)
    except TimeoutError as exc:
        future.cancel()
        raise ProviderTimeout("Query deadline exceeded") from exc


def update(state, event, calls=(), **fields):
    return {
        "trace": [*state.get("trace", []), event],
        "model_calls": [*state.get("model_calls", []), *calls],
        **fields,
    }


def insufficient(state: AgentState):
    return update(
        state,
        "Insufficient evidence",
        answer="I couldn't verify this from the available sources. Please specify the product, full error code or policy detail, or contact the IT help desk.",
        source_used="insufficient_evidence",
        citations=[],
        evidence=[],
    )


def traced_node(name, fn):
    kind = "retriever" if name in ("retrieve_kb", "search_web") else "span"

    def run(state: AgentState):
        with observability.observation(name, kind) as fields:
            result = fn(state)
            observability.record_node(fields, name, result)
            return result

    return run


def build_graph(
    llm: Inference | None = None, *, settings=None, retriever=retrieve, web_search=None
):
    config = settings or get_settings()
    llm = llm or Inference(config)

    def route_question(state: AgentState):
        question = state["question"]
        deadline = monotonic() + config.query_timeout_seconds
        if config.extractive:
            route = "direct" if is_greeting(question) else "kb"
            return update(
                state,
                f"Route: {route}",
                route=route,
                current_query=question,
                attempted=[question],
                retry_count=0,
                deadline=deadline,
                citations=[],
                evidence=[],
            )
        decision, calls = bounded(
            deadline,
            llm.invoke,
            "route_question",
            prompts.ROUTE.format(question=question),
            RouteDecision,
        )
        route = "direct" if decision.route == "direct" and is_greeting(question) else "kb"
        return update(
            state,
            f"Route: {route}",
            calls,
            route=route,
            current_query=question,
            attempted=[question],
            retry_count=0,
            deadline=deadline,
            citations=[],
            evidence=[],
        )

    def direct_answer(state: AgentState):
        if config.extractive:
            return update(
                state,
                "Direct answer",
                answer="Hello! How can I help?",
                source_used="direct",
                citations=[],
            )
        answer, calls = bounded(
            state["deadline"],
            llm.invoke,
            "direct_answer",
            prompts.DIRECT.format(question=state["question"]),
        )
        return update(
            state, "Direct answer", calls, answer=answer, source_used="direct", citations=[]
        )

    def retrieve_kb(state: AgentState):
        hits = bounded(state["deadline"], retriever, state["current_query"])
        return update(state, f"Private KB: {len(hits)} chunks", evidence=hits, citations=[])

    def grade(state: AgentState):
        items = state["evidence"]
        if not items:
            return update(state, "Empty search", grade="weak")
        web = items[0].method == "web"
        if config.extractive and not web:
            q = state["question"]
            if public_search(q, config.web_enabled):
                return update(
                    state, "Public intent requires current sources", grade="weak", selection=[]
                )
            if selection.codes(q) - selection.codes(" ".join(h.content for h in items)):
                return update(state, "Identifier absent", grade="weak", selection=[])
            result, calls = bounded(
                state["deadline"],
                llm.invoke,
                "select_evidence",
                selection.select_prompt(q, items),
                selection.Selection,
            )
            text, _ = selection.render(items, result.picks)
            grade = "good" if text else "weak"
            return update(state, f"Evidence: {grade}", calls, grade=grade, selection=result.picks)
        if not web and not config.grading_enabled:
            return update(state, "KB grading disabled", grade="skipped")
        prompt = prompts.GRADE_WEB if web else prompts.GRADE_KB
        result, calls = bounded(
            state["deadline"],
            llm.invoke,
            "grade_web" if web else "grade_kb",
            prompt.format(question=state["question"], context=context(items)),
            EvidenceGrade,
        )
        return update(state, f"Evidence: {result.grade}", calls, grade=result.grade)

    def fallback(state: AgentState):
        return (
            "search_web" if public_search(state["question"], config.web_enabled) else "insufficient"
        )

    def after_kb(state: AgentState):
        if state["grade"] in ("good", "skipped"):
            return "generate_from_kb"
        if config.extractive and public_search(state["question"], config.web_enabled):
            return fallback(state)
        if config.rewrite_enabled and state["retry_count"] < config.max_retries:
            return "rewrite_query"
        return fallback(state)

    def rewrite_query(state: AgentState):
        text, calls = bounded(
            state["deadline"],
            llm.invoke,
            "rewrite_query",
            prompts.REWRITE.format(question=state["question"], attempted=state["attempted"]),
            selection.Rewrite if config.extractive else None,
        )
        if config.extractive:
            text = text.query
        if not valid_rewrite(state["question"], text, state["attempted"]):
            return update(state, "Rejected rewrite", calls, rewrite_accepted=False, evidence=[])
        return update(
            state,
            "Rewrote private search",
            calls,
            rewrite_accepted=True,
            current_query=text,
            attempted=[*state["attempted"], text],
            retry_count=state["retry_count"] + 1,
            evidence=[],
        )

    def search_web(state: AgentState):
        query = public_search(state["question"], config.web_enabled)
        if not query:
            return update(state, "Web blocked", evidence=[])
        search = web_search
        if search is None:
            if not config.tavily_api_key:
                raise ProviderError("External search is not configured")
            search = TavilySearch(tavily_api_key=config.tavily_api_key, max_results=5).invoke
        try:
            result = bounded(state["deadline"], search, {"query": query})
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("External search failed") from exc
        return update(state, "Approved public search", evidence=web_evidence(result), citations=[])

    def generate(state: AgentState):
        items = state["evidence"]
        web = items[0].method == "web"
        if config.extractive and not web:
            q = state["question"]
            if config.evidence_checks:
                text, labels = selection.bind_identifier(q, items, state["selection"])
                if selection.clarify(q) or selection.unsupported(q, text):
                    return insufficient(state)
            else:
                text, labels = selection.render(items, state["selection"])
            refs = citations(labels, items)
            if not refs or selection.mismatch(q, text):
                return insufficient(state)
            calls = []
            if config.verify_selection and config.grading_enabled:
                verdict, calls = bounded(
                    state["deadline"],
                    llm.invoke,
                    "verify_selection",
                    selection.verify_prompt(q, text),
                    selection.Verdict,
                )
                if verdict.problem != "none":
                    return insufficient({**state, **update(state, "Rejected selection", calls)})
            return update(
                state,
                "Selected source sentences",
                calls,
                answer=text,
                citations=refs,
                source_used="private_kb",
            )
        result, calls = bounded(
            state["deadline"],
            llm.invoke,
            "generate_from_web" if web else "generate_from_kb",
            prompts.ANSWER.format(question=state["question"], context=context(items)),
            GroundedAnswer,
        )
        refs = citations(result.evidence_ids, items)
        if not refs or not result.answer.strip():
            return insufficient({**state, **update(state, "Rejected unsupported answer", calls)})
        prefix = "External web information. Confirm with IT before making changes. " if web else ""
        return update(
            state,
            "Generated answer",
            calls,
            answer=prefix + result.answer.strip(),
            citations=refs,
            source_used="web_search" if web else "private_kb",
        )

    graph = StateGraph(AgentState)
    for name, fn in {
        "route_question": route_question,
        "direct_answer": direct_answer,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade,
        "rewrite_query": rewrite_query,
        "search_web": search_web,
        "grade_web": grade,
        "generate_from_kb": generate,
        "generate_from_web": generate,
        "insufficient": insufficient,
    }.items():
        graph.add_node(name, traced_node(name, fn))
    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
        "route_question", lambda s: s["route"], {"direct": "direct_answer", "kb": "retrieve_kb"}
    )
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges(
        "grade_kb", after_kb, ["generate_from_kb", "rewrite_query", "search_web", "insufficient"]
    )
    graph.add_conditional_edges(
        "rewrite_query",
        lambda s: "retrieve_kb" if s["rewrite_accepted"] else fallback(s),
        ["retrieve_kb", "search_web", "insufficient"],
    )
    graph.add_edge("search_web", "grade_web")
    graph.add_conditional_edges(
        "grade_web", lambda s: s["grade"], {"good": "generate_from_web", "weak": "insufficient"}
    )
    for name in ("direct_answer", "generate_from_kb", "generate_from_web", "insufficient"):
        graph.add_edge(name, END)
    return graph.compile()


agent_graph = build_graph()


def ask(question: str, *, trace_id: str | None = None):
    trace_id = trace_id or uuid4().hex
    with observability.observation(
        "rag.query", "chain", client=observability.get_client(), trace_id=trace_id
    ) as fields:
        result = agent_graph.invoke({"question": question.strip(), "trace_id": trace_id})
        observability.record_node(fields, "rag.query", result)
        return result
