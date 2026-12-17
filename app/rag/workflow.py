from functools import partial
from typing import Literal

from langchain_tavily import TavilySearch
from langgraph.graph import END, START, StateGraph

from app.core.config import get_settings
from app.rag import prompts
from app.rag.providers import Inference
from app.rag.state import AgentState, EvidenceGrade, RouteDecision
from app.rag.vectorstore import get_retriever

settings = get_settings()
_web_search = None


def web_search_tool():
    global _web_search
    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY API KEY NOT FOUND")
        _web_search = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _web_search


def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]


def route_question(state: AgentState, *, llm: Inference):
    decision, calls = llm.invoke(
        "route_question", prompts.ROUTE.format(question=state["question"]), RouteDecision
    )
    return {
        "model_calls": [*state.get("model_calls", []), *calls],
        "source_used": decision.route,
        "trace": add_trace(state, f"Router-> {decision.route.upper()}"),
    }


def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
    return "retrieve_kb" if state["source_used"] == "kb" else "direct_answer"


def retrieve_kb(state: AgentState):
    docs = get_retriever().invoke(state["current_query"])
    return {
        "kb_docs": docs,
        "trace": add_trace(state, f"Private KB retrieval -> {len(docs)} chunks"),
    }


def grade_kb(state: AgentState, *, llm: Inference):
    context = "\n\n".join(
        f"Source: {d.metadata.get('source', 'unknown')}\n{d.page_content}" for d in state["kb_docs"]
    )
    grade, calls = llm.invoke(
        "grade_kb",
        prompts.GRADE_KB.format(question=state["question"], context=context),
        EvidenceGrade,
    )
    return {
        "model_calls": [*state.get("model_calls", []), *calls],
        "kb_grade": grade.grade,
        "trace": add_trace(state, f"KB evidence grade -> {grade.grade.upper()}"),
    }


def after_kb(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
    return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"


def search_web(state: AgentState):
    result = web_search_tool().invoke({"query": state["current_query"]})
    lines, citations = [], []
    if isinstance(result, dict):
        if result.get("answer"):
            lines.append("Search answer: " + result["answer"])
        for item in result.get("results", []):
            title, url, content = (
                item.get("title", ""),
                item.get("url", ""),
                item.get("content", ""),
            )
            lines.append(f"Title: {title}\nUrl: {url}\nContent: {content}")
            citations.append({"title": title or url, "url": url, "type": "web"})
    else:
        lines.append(str(result))
    return {
        "web_results": "\n\n".join(lines),
        "citations": citations,
        "source_used": "web",
        "trace": add_trace(state, "Web Fallback -> Tavily search"),
    }


def grade_web(state: AgentState, *, llm: Inference):
    grade, calls = llm.invoke(
        "grade_web",
        prompts.GRADE_WEB.format(question=state["question"], context=state["web_results"]),
        EvidenceGrade,
    )
    return {
        "model_calls": [*state.get("model_calls", []), *calls],
        "web_grade": grade.grade,
        "trace": add_trace(state, f"Web evidence grade → {grade.grade.upper()}"),
    }


def after_web(state: AgentState) -> Literal["generate_from_web", "rewrite_query", "insufficient"]:
    if state["web_grade"] == "good":
        return "generate_from_web"
    if state["retry_count"] < settings.max_retries:
        return "rewrite_query"
    return "insufficient"


def rewrite_query(state: AgentState, *, llm: Inference):
    rewritten, calls = llm.invoke(
        "rewrite_query", prompts.REWRITE.format(question=state["question"])
    )
    return {
        "model_calls": [*state.get("model_calls", []), *calls],
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(state, f"Query rewrite -> {rewritten}"),
    }


def generate_from_kb(state: AgentState, *, llm: Inference):
    context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in state["kb_docs"]
    )
    answer, calls = llm.invoke(
        "generate_from_kb", prompts.ANSWER_KB.format(question=state["question"], context=context)
    )
    citations = []
    seen = set()
    for d in state["kb_docs"]:
        src = d.metadata.get("source", "Private KB")
        if src not in seen:
            seen.add(src)
            citations.append({"title": src.split("/")[-1], "url": "", "type": "private_kb"})
    return {
        "model_calls": [*state.get("model_calls", []), *calls],
        "answer": answer,
        "source_used": "private_kb",
        "citations": citations,
        "trace": add_trace(state, "Answer generation → PRIVATE KB"),
    }


def generate_from_web(state: AgentState, *, llm: Inference):
    answer, calls = llm.invoke(
        "generate_from_web",
        prompts.ANSWER_WEB.format(question=state["question"], context=state["web_results"]),
    )
    return {
        "model_calls": [*state.get("model_calls", []), *calls],
        "answer": answer,
        "source_used": "web_search",
        "trace": add_trace(state, "Answer generation → WEB SEARCH"),
    }


def direct_answer(state: AgentState, *, llm: Inference):
    answer, calls = llm.invoke("direct_answer", prompts.DIRECT.format(question=state["question"]))
    return {
        "model_calls": [*state.get("model_calls", []), *calls],
        "answer": answer,
        "source_used": "direct",
        "trace": add_trace(state, "Direct response → no retrieval"),
    }


def insufficient(state: AgentState):
    return {
        "answer": "I couldn't find enough reliable evidence in the company knowledge base or external search to answer confidently. Please contact the IT help desk or provide more details.",
        "source_used": "insufficient_evidence",
        "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
    }


def build_graph(llm: Inference | None = None):
    llm = llm or Inference(settings)
    graph = StateGraph(AgentState)
    for name, fn in {
        "route_question": partial(route_question, llm=llm),
        "retrieve_kb": retrieve_kb,
        "grade_kb": partial(grade_kb, llm=llm),
        "search_web": search_web,
        "grade_web": partial(grade_web, llm=llm),
        "rewrite_query": partial(rewrite_query, llm=llm),
        "generate_from_kb": partial(generate_from_kb, llm=llm),
        "generate_from_web": partial(generate_from_web, llm=llm),
        "direct_answer": partial(direct_answer, llm=llm),
        "insufficient": insufficient,
    }.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
        "route_question",
        route_after_router,
        {"retrieve_kb": "retrieve_kb", "direct_answer": "direct_answer"},
    )
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges(
        "grade_kb", after_kb, {"generate_from_kb": "generate_from_kb", "search_web": "search_web"}
    )
    graph.add_edge("search_web", "grade_web")
    graph.add_conditional_edges(
        "grade_web",
        after_web,
        {
            "generate_from_web": "generate_from_web",
            "rewrite_query": "rewrite_query",
            "insufficient": "insufficient",
        },
    )
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("generate_from_web", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("insufficient", END)
    return graph.compile()


agent_graph = build_graph()


def ask(question: str):
    initial: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": [],
        "model_calls": [],
    }
    return agent_graph.invoke(initial)
