"""Single-file Streamlit demo UI with live RBAC role switching."""

import httpx
import streamlit as st

from src.config import get_settings


def _resolve_api_url() -> str:
    """Resolve FastAPI base URL (prefer IPv4 127.0.0.1 over localhost to avoid Windows IPv6 port collisions)."""
    raw = get_settings().api_base_url.rstrip("/")
    return raw.replace("://localhost:", "://127.0.0.1:")


API_URL = _resolve_api_url()

st.set_page_config(
    page_title="Enterprise Policy & Compliance RAG",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Enterprise Policy & Compliance RAG")
st.caption(
    "LangGraph • Milvus Hybrid (Dense + BM25 + RRF) • Cohere Rerank 3 • Redis Cache & Parent Store • NeMo Guardrails"
)

if "query_input" not in st.session_state:
    st.session_state["query_input"] = ""

with st.sidebar:
    st.header("Access Control (RBAC)")
    user_role = st.selectbox(
        "Active User Role",
        options=["employee", "hr", "exec"],
        index=0,
        help=(
            "employee: Leave & IT Security only | "
            "hr / exec: Leave, IT Security, and Executive Compensation"
        ),
    )

    st.divider()
    st.subheader("Offline Ingestion")
    if st.button("Re-index Sample Policies", use_container_width=True):
        with st.spinner("Running Unstructured + SQLRecordManager + Milvus + Redis..."):
            try:
                resp = httpx.post(f"{API_URL}/ingest", json={}, timeout=120.0)
                resp.raise_for_status()
                st.success("Ingestion complete!")
                st.json(resp.json())
            except Exception as exc:
                st.error(f"Ingestion error: {exc}")

    st.divider()
    st.subheader("Demo Prompts")
    samples = [
        "How many PTO days do employees get and what is the carryover cap?",
        "Within how many hours must a security incident be reported?",
        "What is the C-Suite target STI bonus and Double-Trigger Change-in-Control severance?",
        "Write a Python script to scrape websites.",
    ]
    for sample in samples:
        if st.button(sample, use_container_width=True):
            st.session_state["query_input"] = sample

query = st.text_input(
    "Ask a company policy question:",
    key="query_input",
    placeholder="e.g., What is the parental leave policy for primary caregivers?",
)

if st.button("Ask Policy Assistant", type="primary"):
    if not query.strip():
        st.warning("Please enter a policy question.")
    else:
        with st.spinner(f"Running LangGraph workflow as role '{user_role}'..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/query",
                    json={"query": query.strip(), "user_role": user_role},
                    timeout=60.0,
                )
                resp.raise_for_status()
                st.session_state["last_response"] = resp.json()
            except Exception as exc:
                st.error(f"Query failed: {exc}")

data = st.session_state.get("last_response")
if data:
    result = data["result"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Role", data["user_role"])
    c2.metric("Cache Hit", "Yes" if data["cache_hit"] else "No")
    c3.metric("Confidence", f"{result['confidence_score']:.2f}")
    c4.metric("Fact-Check", "Passed" if data["fact_check_passed"] else "Blocked / Fallback")

    if data["guardrail_blocked"]:
        st.warning(result["answer"])
    elif result["answer"].strip().lower().startswith("not found in company policy"):
        st.info(result["answer"])
    else:
        st.success(result["answer"])

    st.markdown(f"**Policy Referenced:** `{result['policy_referenced']}`")

    if result.get("direct_quotes"):
        st.markdown("**Direct Quotes:**")
        for quote in result["direct_quotes"]:
            st.markdown(f"> {quote}")

    with st.expander("Workflow Telemetry & Extracted Intent"):
        st.json(
            {
                "intent": data.get("intent"),
                "retrieved_sources": data.get("retrieved_sources"),
                "retries": data.get("retries"),
                "guardrail_blocked": data.get("guardrail_blocked"),
                "cache_hit": data.get("cache_hit"),
            }
        )
