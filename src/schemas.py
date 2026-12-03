"""Pydantic schemas for structured I/O, API contracts, and LangGraph state."""

from typing import Any, Literal, Optional
from typing_extensions import TypedDict

from pydantic import BaseModel, Field

UserRole = Literal["employee", "hr", "exec"]
VALID_ROLES: tuple[str, ...] = ("employee", "hr", "exec")


class QueryIntent(BaseModel):
    """Structured intent extracted from the user's policy question."""

    intent: Literal[
        "policy_lookup",
        "eligibility_check",
        "comparison",
        "compliance_procedure",
        "out_of_scope",
    ] = Field(description="High-level category of the user's request.")
    topic: str = Field(
        description="Short policy domain label (e.g., PTO, IT Security, Executive Bonus)."
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Key policy terms to aid sparse BM25 matching.",
    )
    rewritten_query: str = Field(
        description="Clear, standalone search query optimized for policy retrieval."
    )


class PolicyResponse(BaseModel):
    """Structured grounded response returned by the RAG workflow."""

    answer: str = Field(
        description=(
            "Clear, accurate answer grounded strictly in the retrieved company policy. "
            "Must be 'Not found in company policy.' if unsupported or unavailable for the user's role."
        )
    )
    policy_referenced: str = Field(
        description="Referenced policy filename(s) and section(s), or 'None' if not found."
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in grounding between 0.0 and 1.0.",
    )
    direct_quotes: list[str] = Field(
        default_factory=list,
        description="Verbatim supporting quotes copied directly from retrieved policy text.",
    )


class ParentChunk(BaseModel):
    """Coarse parent section stored in Redis by parent_id."""

    parent_id: str
    text: str
    source: str
    section: str
    allowed_roles: list[str]


class IngestRequest(BaseModel):
    """Optional API payload to trigger policy ingestion."""

    directory: Optional[str] = Field(
        default=None,
        description="Optional directory path; defaults to configured sample_policies dir.",
    )
    role_overrides: dict[str, list[UserRole]] = Field(
        default_factory=dict,
        description="Optional mapping of filename -> allowed roles.",
    )
    cleanup: Literal["incremental", "full"] = Field(
        default="full",
        description="LangChain Indexing API cleanup mode.",
    )


class IngestResponse(BaseModel):
    """Summary returned by POST /ingest."""

    files_processed: int
    parent_chunks_stored: int
    indexing_stats: dict[str, int]
    cache_entries_cleared: int


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    query: str = Field(min_length=1, description="User policy question.")
    user_role: UserRole = Field(
        default="employee", description="Role of the querying user for RBAC filtering."
    )


class QueryResponse(BaseModel):
    """API response returned by POST /query."""

    query: str
    user_role: UserRole
    cache_hit: bool
    guardrail_blocked: bool
    fact_check_passed: bool
    retries: int
    intent: Optional[QueryIntent] = None
    result: PolicyResponse
    retrieved_sources: list[str] = Field(default_factory=list)


class GraphState(TypedDict, total=False):
    """LangGraph runtime state shared across workflow nodes."""

    query: str
    user_role: str
    intent: Optional[QueryIntent]
    cache_hit: bool
    guardrail_blocked: bool
    guardrail_reason: str
    retrieved_parents: list[dict[str, Any]]
    draft_response: Optional[PolicyResponse]
    fact_check_passed: bool
    retry_count: int
    final_response: Optional[PolicyResponse]
