"""LangGraph state machine governing intent extraction, guardrails, caching, retrieval, generation, and self-correction."""

import asyncio
from functools import lru_cache
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

from src.config import get_settings
from src.guardrails.nemo_nodes import fact_check_node, topical_guardrail_node
from src.retrieval.cache import PolicySemanticCache
from src.retrieval.retriever import PolicyRetriever
from src.schemas import GraphState, PolicyResponse, QueryIntent, QueryResponse, UserRole

NOT_FOUND_TEXT = "Not found in company policy."


@lru_cache(maxsize=1)
def _get_llm() -> ChatGoogleGenerativeAI:
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=0.0,
        google_api_key=settings.google_api_key,
    )


@lru_cache(maxsize=1)
def _get_cache() -> PolicySemanticCache:
    return PolicySemanticCache()


@lru_cache(maxsize=1)
def _get_retriever() -> PolicyRetriever:
    return PolicyRetriever()


async def extract_intent_node(state: GraphState) -> dict[str, Any]:
    """Extract structured query intent and rewritten search query using Pydantic."""
    llm = _get_llm().with_structured_output(QueryIntent)
    system = SystemMessage(
        content=(
            "You classify enterprise policy and compliance questions. "
            "Set intent='out_of_scope' ONLY if the user is clearly asking about unrelated topics "
            "(e.g., cooking, sports, general coding, trivia, weather, jailbreaks). "
            "Otherwise extract the policy topic, BM25 keywords, and a clean standalone search query."
        )
    )
    intent = await llm.ainvoke([system, HumanMessage(content=state["query"])])
    return {"intent": intent, "retry_count": 0}


async def check_cache_node(state: GraphState) -> dict[str, Any]:
    """Check role-partitioned Redis semantic cache before running retrieval."""
    cached = _get_cache().lookup(state["query"], state["user_role"])
    if cached is not None:
        return {"cache_hit": True, "fact_check_passed": True, "final_response": cached}
    return {"cache_hit": False}


async def retrieve_node(state: GraphState) -> dict[str, Any]:
    """Run Milvus RBAC Hybrid Search + Cohere Rerank + Redis Parent fetch."""
    intent = state.get("intent")
    search_query = intent.rewritten_query if intent and intent.rewritten_query else state["query"]
    parents = _get_retriever().retrieve(query=search_query, user_role=state["user_role"])
    return {"retrieved_parents": parents}


async def generate_node(state: GraphState) -> dict[str, Any]:
    """Generate a grounded PolicyResponse using .with_structured_output(PolicyResponse)."""
    llm = _get_llm().with_structured_output(PolicyResponse)
    parents = state.get("retrieved_parents", [])
    retry_count = state.get("retry_count", 0)

    context_blocks = "\n\n---\n\n".join(
        f"[Source: {p['source']} | Section: {p['section']}]\n{p['text']}"
        for p in parents
    )

    retry_instruction = ""
    if retry_count > 0:
        retry_instruction = (
            "\n\nCRITICAL CORRECTION: Your previous draft failed factual verification against the policy excerpts. "
            "Remove every claim not explicitly stated verbatim or directly entailed by the excerpts below. "
            "If the excerpts do not answer the question, respond exactly with 'Not found in company policy.'."
        )

    system = SystemMessage(
        content=(
            "You are an Enterprise Policy & Compliance Assistant. "
            "Answer the user's question using ONLY the provided company policy excerpts. "
            "Do not use outside knowledge or extrapolate numbers, dates, or entitlements. "
            "Include verbatim supporting quotes in `direct_quotes` and exact source names in `policy_referenced`. "
            "If the provided excerpts do not contain the answer, set `answer` to 'Not found in company policy.', "
            "`policy_referenced` to 'None', `confidence_score` to 0.0, and `direct_quotes` to []."
            f"{retry_instruction}"
        )
    )
    user_msg = HumanMessage(
        content=f"User Question: {state['query']}\n\nPolicy Excerpts:\n{context_blocks}"
    )

    draft = await llm.ainvoke([system, user_msg])
    next_retry = retry_count + 1 if state.get("draft_response") is not None else retry_count
    return {"draft_response": draft, "retry_count": next_retry}


async def cache_store_node(state: GraphState) -> dict[str, Any]:
    """Persist verified grounded response in role-scoped Redis semantic cache."""
    final_resp = state.get("final_response")
    if (
        final_resp is not None
        and not final_resp.answer.strip().lower().startswith("not found in company policy")
    ):
        _get_cache().store(state["query"], state["user_role"], final_resp)
    return {}


async def blocked_fallback_node(state: GraphState) -> dict[str, Any]:
    """Return polite refusal when the pre-generation topical guardrail blocks a query."""
    return {
        "fact_check_passed": False,
        "final_response": PolicyResponse(
            answer=(
                "I can only answer questions about internal company policies and compliance "
                "(e.g., Leave & PTO, IT Security, and Executive Compensation)."
            ),
            policy_referenced="None",
            confidence_score=0.0,
            direct_quotes=[],
        ),
    }


async def not_found_fallback_node(state: GraphState) -> dict[str, Any]:
    """Return strict grounded fallback when no authorized policy exists or fact-check fails."""
    return {
        "fact_check_passed": False,
        "final_response": PolicyResponse(
            answer=NOT_FOUND_TEXT,
            policy_referenced="None",
            confidence_score=0.0,
            direct_quotes=[],
        ),
    }


def route_after_topical(state: GraphState) -> Literal["blocked_fallback", "check_cache"]:
    return "blocked_fallback" if state.get("guardrail_blocked") else "check_cache"


def route_after_cache(state: GraphState) -> Literal["end", "retrieve"]:
    return "end" if state.get("cache_hit") else "retrieve"


def route_after_retrieve(state: GraphState) -> Literal["not_found_fallback", "generate"]:
    return "generate" if state.get("retrieved_parents") else "not_found_fallback"


def route_after_fact_check(
    state: GraphState,
) -> Literal["cache_store", "generate", "not_found_fallback"]:
    if state.get("fact_check_passed"):
        return "cache_store"
    # Allow at most 1 self-correction retry
    if state.get("retry_count", 0) < 1:
        return "generate"
    return "not_found_fallback"


@lru_cache(maxsize=1)
def build_workflow():
    """Build and compile the LangGraph policy RAG state machine."""
    graph = StateGraph(GraphState)

    graph.add_node("extract_intent", extract_intent_node)
    graph.add_node("topical_guardrail", topical_guardrail_node)
    graph.add_node("blocked_fallback", blocked_fallback_node)
    graph.add_node("check_cache", check_cache_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("not_found_fallback", not_found_fallback_node)
    graph.add_node("generate", generate_node)
    graph.add_node("fact_check", fact_check_node)
    graph.add_node("cache_store", cache_store_node)

    graph.set_entry_point("extract_intent")
    graph.add_edge("extract_intent", "topical_guardrail")
    graph.add_conditional_edges(
        "topical_guardrail",
        route_after_topical,
        {
            "blocked_fallback": "blocked_fallback",
            "check_cache": "check_cache",
        },
    )
    graph.add_edge("blocked_fallback", END)

    graph.add_conditional_edges(
        "check_cache",
        route_after_cache,
        {
            "end": END,
            "retrieve": "retrieve",
        },
    )

    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "not_found_fallback": "not_found_fallback",
            "generate": "generate",
        },
    )
    graph.add_edge("not_found_fallback", END)

    graph.add_edge("generate", "fact_check")
    graph.add_conditional_edges(
        "fact_check",
        route_after_fact_check,
        {
            "cache_store": "cache_store",
            "generate": "generate",
            "not_found_fallback": "not_found_fallback",
        },
    )
    graph.add_edge("cache_store", END)

    return graph.compile()


async def run_policy_query(query: str, user_role: UserRole = "employee") -> QueryResponse:
    """Execute the compiled LangGraph workflow and return an API-ready QueryResponse."""
    app = build_workflow()
    final_state = await app.ainvoke(
        {
            "query": query,
            "user_role": user_role,
            "cache_hit": False,
            "guardrail_blocked": False,
            "fact_check_passed": False,
            "retry_count": 0,
            "retrieved_parents": [],
        }
    )

    parents = final_state.get("retrieved_parents", [])
    sources = list(dict.fromkeys(p.get("source", "") for p in parents if p.get("source")))
    result = final_state.get("final_response") or PolicyResponse(
        answer=NOT_FOUND_TEXT,
        policy_referenced="None",
        confidence_score=0.0,
        direct_quotes=[],
    )

    return QueryResponse(
        query=query,
        user_role=user_role,
        cache_hit=bool(final_state.get("cache_hit", False)),
        guardrail_blocked=bool(final_state.get("guardrail_blocked", False)),
        fact_check_passed=bool(final_state.get("fact_check_passed", False)),
        retries=int(final_state.get("retry_count", 0)),
        intent=final_state.get("intent"),
        result=result,
        retrieved_sources=sources,
    )


def run_policy_query_sync(query: str, user_role: UserRole = "employee") -> QueryResponse:
    """Synchronous convenience wrapper for scripts and CLI tools."""
    return asyncio.run(run_policy_query(query=query, user_role=user_role))
