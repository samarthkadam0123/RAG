"""Role-aware Redis semantic query cache using RediSearch vector similarity."""

import hashlib
import logging
from typing import Optional

import numpy as np
import redis
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.query import Query

try:
    from redis.commands.search.index_definition import IndexDefinition, IndexType
except ImportError:  # pragma: no cover
    from redis.commands.search.indexDefinition import IndexDefinition, IndexType

from src.config import get_settings
from src.schemas import PolicyResponse, VALID_ROLES

logger = logging.getLogger(__name__)

CACHE_KEY_PREFIX = "cache:"


class PolicySemanticCache:
    """Semantic cache strictly partitioned by user_role so answers never leak across roles."""

    def __init__(self) -> None:
        self.settings = get_settings()
        # Use decode_responses=False for binary float32 vector payloads
        self.redis = redis.Redis.from_url(self.settings.redis_url, decode_responses=False)
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.settings.embedding_model,
            google_api_key=self.settings.google_api_key,
        )
        self.index_name = self.settings.cache_index_name
        self._index_ready = False

    def _ensure_index(self) -> None:
        if self._index_ready:
            return
        try:
            self.redis.ft(self.index_name).info()
            self._index_ready = True
            return
        except Exception:
            pass

        schema = (
            TagField("user_role"),
            TextField("query_text"),
            TextField("response_json"),
            VectorField(
                "embedding",
                "FLAT",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self.settings.embedding_dim,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        definition = IndexDefinition(
            prefix=[CACHE_KEY_PREFIX],
            index_type=IndexType.HASH,
        )
        self.redis.ft(self.index_name).create_index(schema, definition=definition)
        self._index_ready = True

    def _embed_bytes(self, text: str) -> bytes:
        vec = self.embeddings.embed_query(text)
        return np.asarray(vec, dtype=np.float32).tobytes()

    def lookup(self, query: str, user_role: str) -> Optional[PolicyResponse]:
        """Return cached PolicyResponse if a semantically similar query exists for the exact role."""
        if user_role not in VALID_ROLES:
            raise ValueError(f"Invalid user_role: {user_role}")

        try:
            self._ensure_index()
            vec_bytes = self._embed_bytes(query)
            q = (
                Query(
                    f"(@user_role:{{{user_role}}})=>[KNN 1 @embedding $vec AS vector_distance]"
                )
                .sort_by("vector_distance")
                .return_fields("response_json", "vector_distance", "query_text")
                .dialect(2)
            )
            res = self.redis.ft(self.index_name).search(
                q, query_params={"vec": vec_bytes}
            )
            if not res.docs:
                return None

            top_doc = res.docs[0]
            distance = float(top_doc.vector_distance)
            similarity = 1.0 - distance
            if similarity < self.settings.cache_similarity_threshold:
                return None

            raw_json = top_doc.response_json
            if isinstance(raw_json, bytes):
                raw_json = raw_json.decode("utf-8")
            logger.info(
                "Semantic cache HIT for role=%s (similarity=%.4f)",
                user_role,
                similarity,
            )
            return PolicyResponse.model_validate_json(raw_json)
        except Exception as exc:
            logger.warning("Semantic cache lookup skipped due to error: %s", exc)
            return None

    def store(self, query: str, user_role: str, response: PolicyResponse) -> None:
        """Store a verified PolicyResponse in Redis keyed by role and query embedding."""
        if user_role not in VALID_ROLES:
            raise ValueError(f"Invalid user_role: {user_role}")

        try:
            self._ensure_index()
            vec_bytes = self._embed_bytes(query)
            digest = hashlib.sha256(f"{user_role}::{query}".encode("utf-8")).hexdigest()[:24]
            key = f"{CACHE_KEY_PREFIX}{user_role}:{digest}"

            self.redis.hset(
                key,
                mapping={
                    "user_role": user_role,
                    "query_text": query,
                    "response_json": response.model_dump_json(),
                    "embedding": vec_bytes,
                },
            )
            self.redis.expire(key, self.settings.cache_ttl_seconds)
        except Exception as exc:
            logger.warning("Semantic cache store skipped due to error: %s", exc)

    def clear_all(self) -> int:
        """Delete all cached query entries (e.g., after re-ingestion)."""
        keys = list(self.redis.scan_iter(match=f"{CACHE_KEY_PREFIX}*"))
        if not keys:
            return 0
        return int(self.redis.delete(*keys))
