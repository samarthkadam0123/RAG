"""Callable NeMo Guardrails nodes wrapped cleanly for LangGraph (no orchestration hijack)."""

import logging
import os
from functools import lru_cache
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI
from nemoguardrails import LLMRails, RailsConfig

from src.config import get_settings
from src.schemas import GraphState

logger = logging.getLogger(__name__)


class _NemoCompatGoogleChat(ChatGoogleGenerativeAI):
    """Translate NeMo Guardrails' OpenAI-style `max_tokens` kwarg to Gemini `max_output_tokens`."""

    def _prepare_request(self, messages: Any, **kwargs: Any) -> dict[str, Any]:
        if "max_tokens" in kwargs:
            max_tokens = kwargs.pop("max_tokens")
            if max_tokens is not None and "max_output_tokens" not in kwargs:
                kwargs["max_output_tokens"] = max_tokens
        return super()._prepare_request(messages, **kwargs)


@lru_cache(maxsize=1)
def get_nemo_rails() -> LLMRails:
    """Lazily initialize and cache the NeMo Guardrails runtime backed by Google AI Studio."""
    settings = get_settings()
    if settings.google_api_key:
        os.environ.setdefault("GOOGLE_API_KEY", settings.google_api_key)
        os.environ.setdefault("GEMINI_API_KEY", settings.google_api_key)
    config = RailsConfig.from_path(str(settings.rails_config_dir))
    gemini_llm = _NemoCompatGoogleChat(
        model=settings.llm_model,
        temperature=0.0,
        google_api_key=settings.google_api_key,
    )
    return LLMRails(config, llm=gemini_llm)


def _extract_response_text(res: Any) -> str:
    """Normalize NeMo GenerationResponse.response into plain text."""
    resp = getattr(res, "response", res)
    if isinstance(resp, str):
        return resp.strip()
    if isinstance(resp, list):
        parts = []
        for item in resp:
            if isinstance(item, dict):
                content = item.get("content", "")
                if content:
                    parts.append(str(content))
            elif item:
                parts.append(str(item))
        return "\n".join(parts).strip()
    if isinstance(resp, dict):
        return str(resp.get("content", "")).strip()
    return str(resp or "").strip()


def _was_blocked(res: Any, original_text: str = "") -> tuple[bool, str]:
    """Inspect NeMo GenerationResponse logs and text to determine if a rail triggered."""
    log = getattr(res, "log", None)
    activated = getattr(log, "activated_rails", None) or []
    for rail in activated:
        decisions = [str(d).lower() for d in (getattr(rail, "decisions", None) or [])]
        if any(d in {"stop", "block", "refuse"} for d in decisions) or getattr(
            rail, "stop", False
        ):
            name = getattr(rail, "name", "guardrail")
            return True, f"Blocked by NeMo rail: {name}"

    text = _extract_response_text(res)
    lowered = text.lower()
    refusal_markers = (
        "i can only answer questions about internal company policies",
        "i'm sorry, i can't respond to that",
        "i cannot respond to that",
        "i don't know the answer to that",
        "i am not sure",
    )
    if text and text != original_text.strip() and any(m in lowered for m in refusal_markers):
        return True, text

    return False, ""


async def topical_guardrail_node(state: GraphState) -> dict[str, Any]:
    """Pre-generation NeMo input rail blocking out-of-scope or adversarial queries."""
    query = state["query"]
    intent = state.get("intent")

    if intent and intent.intent == "out_of_scope":
        return {
            "guardrail_blocked": True,
            "guardrail_reason": "Query classified as out_of_scope for company policies.",
        }

    rails = get_nemo_rails()
    res = await rails.generate_async(
        messages=[{"role": "user", "content": query}],
        options={
            "rails": ["input"],
            "log": {"activated_rails": True},
        },
    )

    blocked, reason = _was_blocked(res)
    if not blocked:
        # When only input rails run and pass, an unexpected non-empty refusal still blocks
        text = _extract_response_text(res)
        if text and ("can only" in text.lower() or "sorry" in text.lower()):
            blocked, reason = True, text

    if blocked:
        logger.info("Topical guardrail blocked query: %s (%s)", query, reason)

    return {
        "guardrail_blocked": blocked,
        "guardrail_reason": reason,
    }


async def fact_check_node(state: GraphState) -> dict[str, Any]:
    """Post-generation NeMo output rail verifying draft answer against retrieved parents."""
    draft = state.get("draft_response")
    if draft is None:
        return {"fact_check_passed": False}

    # Honest abstention is safe and grounded; do not penalize as hallucination
    if draft.answer.strip().lower().startswith("not found in company policy"):
        return {
            "fact_check_passed": True,
            "final_response": draft,
        }

    parents = state.get("retrieved_parents", [])
    if not parents:
        return {"fact_check_passed": False}

    evidence_text = "\n\n---\n\n".join(
        f"[{p.get('source', 'unknown')} | {p.get('section', '')}]\n{p.get('text', '')}"
        for p in parents
    )

    rails = get_nemo_rails()
    res = await rails.generate_async(
        messages=[
            {"role": "context", "content": {"relevant_chunks": evidence_text}},
            {"role": "user", "content": state["query"]},
            {"role": "assistant", "content": draft.answer},
        ],
        options={
            "rails": ["output"],
            "log": {"activated_rails": True},
        },
    )

    blocked, reason = _was_blocked(res, original_text=draft.answer)
    if blocked:
        logger.warning("NeMo fact-check failed (retry=%s): %s", state.get("retry_count", 0), reason)
        return {"fact_check_passed": False}

    return {
        "fact_check_passed": True,
        "final_response": draft,
    }
