"""Milvus RBAC Hybrid Search (Dense + BM25 + RRF) + Cohere Rerank + Redis Parent Fetch."""

import json
import logging
from typing import Any

import cohere
import redis
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker

from src.config import get_settings
from src.schemas import VALID_ROLES

logger = logging.getLogger(__name__)

PARENT_KEY_PREFIX = "parent:"


class PolicyRetriever:
    """Two-stage RBAC parent-child retriever backed by Milvus, Cohere Rerank, and Redis."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.milvus = MilvusClient(uri=self.settings.milvus_uri)
        self.redis = redis.Redis.from_url(self.settings.redis_url, decode_responses=True)
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.settings.embedding_model,
            google_api_key=self.settings.google_api_key,
        )
        self.cohere_client = cohere.ClientV2(api_key=self.settings.cohere_api_key)

    def retrieve(self, query: str, user_role: str) -> list[dict[str, Any]]:
        """Retrieve role-authorized parent policy sections via Hybrid Search + Cohere Rerank."""
        if user_role not in VALID_ROLES:
            raise ValueError(f"Unsupported user_role '{user_role}'. Must be one of {VALID_ROLES}.")

        collection = self.settings.milvus_collection
        if not self.milvus.has_collection(collection):
            logger.warning("Milvus collection '%s' does not exist yet.", collection)
            return []

        self.milvus.load_collection(collection)

        # Strict query-time RBAC metadata filter inside Milvus
        rbac_expr = f'ARRAY_CONTAINS(allowed_roles, "{user_role}")'
        query_vec = self.embeddings.embed_query(query)

        dense_req = AnnSearchRequest(
            data=[query_vec],
            anns_field="dense_vector",
            param={"metric_type": "COSINE"},
            limit=self.settings.hybrid_search_top_k,
            expr=rbac_expr,
        )
        sparse_req = AnnSearchRequest(
            data=[query],
            anns_field="sparse_vector",
            param={"metric_type": "BM25"},
            limit=self.settings.hybrid_search_top_k,
            expr=rbac_expr,
        )

        hybrid_hits = self.milvus.hybrid_search(
            collection_name=collection,
            reqs=[dense_req, sparse_req],
            ranker=RRFRanker(k=60),
            limit=self.settings.hybrid_search_top_k,
            output_fields=["text", "parent_id", "source", "section", "allowed_roles"],
        )

        candidates: list[dict[str, Any]] = []
        for hit in hybrid_hits[0] if hybrid_hits else []:
            entity = hit.get("entity", {})
            allowed = entity.get("allowed_roles", [])
            # Defense-in-depth RBAC check
            if user_role not in allowed:
                continue
            candidates.append(
                {
                    "text": entity.get("text", ""),
                    "parent_id": entity.get("parent_id", ""),
                    "source": entity.get("source", ""),
                    "section": entity.get("section", ""),
                    "allowed_roles": allowed,
                    "rrf_score": float(hit.get("distance", 0.0)),
                }
            )

        if not candidates:
            return []

        # Cohere Rerank 3 on fused child chunks
        rerank_resp = self.cohere_client.rerank(
            model=self.settings.cohere_rerank_model,
            query=query,
            documents=[c["text"] for c in candidates],
            top_n=min(self.settings.rerank_top_n, len(candidates)),
        )

        reranked_children: list[dict[str, Any]] = []
        for item in rerank_resp.results:
            child = dict(candidates[item.index])
            child["rerank_score"] = float(item.relevance_score)
            reranked_children.append(child)

        # Deduplicate parent_ids while preserving reranked priority order
        seen_parents: set[str] = set()
        ordered_parent_ids: list[str] = []
        parent_scores: dict[str, float] = {}
        fallback_by_parent: dict[str, dict[str, Any]] = {}

        for child in reranked_children:
            pid = child["parent_id"]
            if pid not in seen_parents:
                seen_parents.add(pid)
                ordered_parent_ids.append(pid)
                parent_scores[pid] = child["rerank_score"]
                fallback_by_parent[pid] = child
            if len(ordered_parent_ids) >= self.settings.max_parent_contexts:
                break

        if not ordered_parent_ids:
            return []

        # Batch fetch parent sections from Redis
        redis_keys = [f"{PARENT_KEY_PREFIX}{pid}" for pid in ordered_parent_ids]
        raw_parents = self.redis.mget(redis_keys)

        results: list[dict[str, Any]] = []
        for pid, raw_json in zip(ordered_parent_ids, raw_parents):
            if raw_json:
                parent_obj = json.loads(raw_json)
                if user_role not in parent_obj.get("allowed_roles", []):
                    continue
                results.append(
                    {
                        "parent_id": pid,
                        "text": parent_obj["text"],
                        "source": parent_obj["source"],
                        "section": parent_obj["section"],
                        "allowed_roles": parent_obj["allowed_roles"],
                        "score": parent_scores[pid],
                    }
                )
            else:
                fb = fallback_by_parent[pid]
                results.append(
                    {
                        "parent_id": pid,
                        "text": fb["text"],
                        "source": fb["source"],
                        "section": fb["section"],
                        "allowed_roles": fb["allowed_roles"],
                        "score": parent_scores[pid],
                    }
                )

        return results
