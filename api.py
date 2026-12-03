"""Minimal FastAPI backend exposing /ingest and /query endpoints."""

import logging

from fastapi import FastAPI, HTTPException

from src.graph.workflow import run_policy_query
from src.ingestion.indexer import ingest_policies
from src.schemas import IngestRequest, IngestResponse, QueryRequest, QueryResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Enterprise Policy & Compliance RAG API",
    version="1.0.0",
    description="RBAC-enforced hybrid RAG with LangGraph, Milvus, Redis, Cohere Rerank, and NeMo Guardrails.",
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(payload: IngestRequest | None = None) -> IngestResponse:
    """Trigger incremental policy ingestion into Milvus, Redis, and SQLRecordManager."""
    req = payload or IngestRequest()
    try:
        return ingest_policies(
            directory=req.directory,
            role_overrides=req.role_overrides or None,
            cleanup=req.cleanup,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(payload: QueryRequest) -> QueryResponse:
    """Execute the LangGraph policy RAG workflow with strict RBAC filtering."""
    try:
        return await run_policy_query(query=payload.query, user_role=payload.user_role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
