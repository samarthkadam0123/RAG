"""Incremental indexing pipeline: SQLRecordManager + Milvus Hybrid Schema + Redis Parent Store."""

import json
import logging
from pathlib import Path
from typing import Any, Iterable, Optional

import redis
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pymilvus import DataType, Function, FunctionType, MilvusClient

try:
    from langchain_classic.indexes import SQLRecordManager, index
except ImportError:  # pragma: no cover
    from langchain.indexes import SQLRecordManager, index

from src.config import get_settings
from src.ingestion.parser import parse_policy_directory
from src.retrieval.cache import PolicySemanticCache
from src.schemas import IngestResponse, ParentChunk

logger = logging.getLogger(__name__)

PARENT_KEY_PREFIX = "parent:"


class MilvusPolicyVectorStore(VectorStore):
    """Minimal LangChain VectorStore adapter over Milvus with dense + BM25 sparse fields."""

    def __init__(
        self,
        uri: str,
        collection_name: str,
        embedding: Embeddings,
        embedding_dim: int = 3072,
    ) -> None:
        self.client = MilvusClient(uri=uri)
        self.collection_name = collection_name
        self._embedding = embedding
        self.embedding_dim = embedding_dim
        self._ensure_collection()

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    def _ensure_collection(self) -> None:
        if self.client.has_collection(self.collection_name):
            self.client.load_collection(self.collection_name)
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(
            field_name="id",
            datatype=DataType.VARCHAR,
            max_length=128,
            is_primary=True,
        )
        schema.add_field(
            field_name="dense_vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.embedding_dim,
        )
        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=8192,
            enable_analyzer=True,
        )
        schema.add_field(
            field_name="sparse_vector",
            datatype=DataType.SPARSE_FLOAT_VECTOR,
        )
        schema.add_field(
            field_name="allowed_roles",
            datatype=DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=16,
            max_length=64,
        )
        schema.add_field(
            field_name="parent_id",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="source",
            datatype=DataType.VARCHAR,
            max_length=512,
        )
        schema.add_field(
            field_name="section",
            datatype=DataType.VARCHAR,
            max_length=512,
        )

        bm25_fn = Function(
            name="text_bm25",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse_vector"],
        )
        schema.add_function(bm25_fn)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={"drop_ratio_build": 0.0},
        )
        index_params.add_index(
            field_name="allowed_roles",
            index_type="AUTOINDEX",
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        self.client.load_collection(self.collection_name)

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[list[dict]] = None,
        *,
        ids: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> list[str]:
        text_list = list(texts)
        meta_list = metadatas or [{} for _ in text_list]
        docs = [
            Document(page_content=t, metadata=m) for t, m in zip(text_list, meta_list)
        ]
        return self.add_documents(docs, ids=ids, **kwargs)

    def add_documents(
        self,
        documents: list[Document],
        ids: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> list[str]:
        if not documents:
            return []

        texts = [doc.page_content for doc in documents]
        vectors = self._embedding.embed_documents(texts)
        doc_ids = ids or [str(i) for i in range(len(documents))]

        rows = []
        for doc_id, doc, vec in zip(doc_ids, documents, vectors):
            meta = doc.metadata or {}
            rows.append(
                {
                    "id": str(doc_id),
                    "dense_vector": vec,
                    "text": doc.page_content[:8190],
                    "allowed_roles": [str(r) for r in meta.get("allowed_roles", [])],
                    "parent_id": str(meta.get("parent_id", "")),
                    "source": str(meta.get("source", ""))[:510],
                    "section": str(meta.get("section", ""))[:510],
                }
            )

        self.client.upsert(collection_name=self.collection_name, data=rows)
        self.client.flush(collection_name=self.collection_name)
        return doc_ids

    def delete(self, ids: Optional[list[str]] = None, **kwargs: Any) -> Optional[bool]:
        if not ids:
            return True
        self.client.delete(collection_name=self.collection_name, ids=[str(i) for i in ids])
        return True

    def similarity_search(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[Document]:
        query_vec = self._embedding.embed_query(query)
        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vec],
            anns_field="dense_vector",
            limit=k,
            output_fields=["text", "parent_id", "source", "section", "allowed_roles"],
        )
        docs: list[Document] = []
        for hit in results[0]:
            ent = hit.get("entity", {})
            docs.append(
                Document(
                    page_content=ent.get("text", ""),
                    metadata={
                        "parent_id": ent.get("parent_id", ""),
                        "source": ent.get("source", ""),
                        "section": ent.get("section", ""),
                        "allowed_roles": ent.get("allowed_roles", []),
                    },
                )
            )
        return docs

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: Optional[list[dict]] = None,
        **kwargs: Any,
    ) -> "MilvusPolicyVectorStore":
        raise NotImplementedError("Use MilvusPolicyVectorStore(...) directly.")


def _sync_parents_to_redis(
    parents: list[ParentChunk],
    redis_client: redis.Redis,
    cleanup_full: bool,
) -> int:
    """Persist parent chunks in Redis by parent_id and remove stale keys if full cleanup."""
    active_keys = {f"{PARENT_KEY_PREFIX}{p.parent_id}" for p in parents}
    if cleanup_full:
        existing_keys = list(redis_client.scan_iter(match=f"{PARENT_KEY_PREFIX}*"))
        stale_keys = [
            k.decode("utf-8") if isinstance(k, bytes) else k
            for k in existing_keys
            if (k.decode("utf-8") if isinstance(k, bytes) else k) not in active_keys
        ]
        if stale_keys:
            redis_client.delete(*stale_keys)

    if parents:
        pipe = redis_client.pipeline()
        for parent in parents:
            pipe.set(f"{PARENT_KEY_PREFIX}{parent.parent_id}", parent.model_dump_json())
        pipe.execute()

    return len(parents)


def ingest_policies(
    directory: Optional[str] = None,
    role_overrides: Optional[dict[str, list[str]]] = None,
    cleanup: str = "full",
) -> IngestResponse:
    """Run end-to-end offline policy ingestion into Milvus, Redis, and SQLRecordManager."""
    settings = get_settings()
    target_dir = Path(directory) if directory else settings.policies_dir

    files_processed, parents, child_docs = parse_policy_directory(
        directory=target_dir,
        role_overrides=role_overrides,
    )

    redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    parent_count = _sync_parents_to_redis(
        parents,
        redis_client=redis_client,
        cleanup_full=(cleanup == "full"),
    )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
    vector_store = MilvusPolicyVectorStore(
        uri=settings.milvus_uri,
        collection_name=settings.milvus_collection,
        embedding=embeddings,
        embedding_dim=settings.embedding_dim,
    )

    namespace = f"milvus/{settings.milvus_collection}"
    record_manager = SQLRecordManager(
        namespace=namespace,
        db_url=settings.sql_record_manager_db,
    )
    record_manager.create_schema()

    indexing_stats = index(
        docs_source=child_docs,
        record_manager=record_manager,
        vector_store=vector_store,
        cleanup=cleanup,
        source_id_key="source",
    )

    # Invalidate semantic cache so updated policies take effect immediately
    cache = PolicySemanticCache()
    cleared = cache.clear_all()

    logger.info(
        "Ingestion complete: %d files, %d parents, indexing=%s, cache_cleared=%d",
        files_processed,
        parent_count,
        indexing_stats,
        cleared,
    )

    return IngestResponse(
        files_processed=files_processed,
        parent_chunks_stored=parent_count,
        indexing_stats={k: int(v) for k, v in indexing_stats.items()},
        cache_entries_cleared=cleared,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = ingest_policies()
    print(result.model_dump_json(indent=2))
