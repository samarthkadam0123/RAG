# Enterprise Policy & Compliance RAG

A clean, modular, Git-ready **Enterprise Policy & Compliance RAG System** built with **LangGraph**, **Unstructured**, **LangChain Indexing API (`SQLRecordManager`)**, **Milvus Hybrid Search (Dense + BM25 + RRF)**, **Cohere Rerank 3**, **Redis Stack**, **NVIDIA NeMo Guardrails**, **FastAPI**, **Streamlit**, and **Ragas**.

---

## Architecture Overview

1. **Offline Ingestion (`src/ingestion/`)**
   - `parser.py`: Uses `unstructured` (`partition_md` / `partition_text`) for structure-aware parsing into **Parent sections** (~1500 tokens) and **Child chunks** (~250 tokens), tagging every chunk with `allowed_roles` from YAML frontmatter or policy role mappings.
   - `indexer.py`: Uses **LangChain Indexing API** (`SQLRecordManager` backed by local SQLite) for hash-based incremental upserts and stale chunk deletions, storing **Parent chunks** in Redis (`parent:<parent_id>`) and indexing **Child chunks** in Milvus with both `gemini-embedding-001` dense vectors (Google AI Studio) and native Milvus `BM25` sparse vectors.

2. **Online Query Workflow (`src/graph/workflow.py`)**
   - **Intent Extraction**: `.with_structured_output(QueryIntent)` extracts policy topic, BM25 keywords, and a rewritten standalone query.
   - **Pre-Generation Topical Guardrail**: `NVIDIA NeMo Guardrails` input rail (`self check input` + Colang topical flow) blocks out-of-scope and jailbreak queries inside a LangGraph node without taking over orchestration.
   - **Role-Aware Semantic Cache**: `Redis Stack` RediSearch vector index partitioned strictly by `@user_role` tag so cached answers never leak across roles.
   - **RBAC Hybrid Retrieval + Rerank**: Milvus executes `ARRAY_CONTAINS(allowed_roles, "<role>")` filtered Dense + BM25 search merged with `RRFRanker`, reranks top child chunks with **Cohere `rerank-v3.5`**, and fetches deduplicated Parent chunks from Redis.
   - **Structured Generation & Fact-Checking**: `.with_structured_output(PolicyResponse)` produces `answer`, `policy_referenced`, `confidence_score`, and `direct_quotes`. A post-generation NeMo `self check facts` node verifies grounding against retrieved parent chunks, allowing one self-correction loop before falling back to `"Not found in company policy."`.

3. **Evaluation (`eval/run_ragas.py`)**
   - Evaluates **Context Precision**, **Context Recall**, **Faithfulness**, and **Answer Relevance** using **Ragas** against `eval/golden_dataset.json`.

---

## Project Structure

```text
enterprise-policy-rag/
├── config/rails/              # Minimal NeMo Guardrails config.yml & rails.co
├── data/sample_policies/      # Synthetic RBAC-tagged policies (leave, IT security, exec comp)
├── eval/                      # Golden Q&A dataset & Ragas evaluation runner
├── src/
│   ├── config.py              # Pydantic Settings loading from .env
│   ├── schemas.py             # Pydantic I/O & LangGraph GraphState schemas
│   ├── ingestion/             # Unstructured parser + SQLRecordManager/Milvus/Redis indexer
│   ├── retrieval/             # Role-aware Redis semantic cache + Hybrid/Cohere retriever
│   ├── guardrails/            # NeMo Guardrails wrapped as LangGraph async nodes
│   └── graph/                 # Compiled LangGraph state machine
├── api.py                     # FastAPI backend (/ingest, /query)
├── app.py                     # Streamlit demo UI with live RBAC role selector
├── docker-compose.yml         # Redis Stack + Milvus Standalone (etcd + minio + milvus)
├── requirements.txt           # Pinned Python 3.11+ dependencies
└── .env.example               # Environment variable template
```

---

## Quickstart

### 1. Prerequisites
- Python **3.11** or **3.12**
- Docker & Docker Compose
- API keys for **Google AI Studio** (`GOOGLE_API_KEY`) and **Cohere** (`COHERE_API_KEY`)

### 2. Configure Environment & Start Infrastructure
```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY and COHERE_API_KEY

docker compose up -d
```

### 3. Install Python Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Ingest Sample Policies
Run the offline ingestion pipeline directly (or via `POST /ingest`):
```bash
python -m src.ingestion.indexer
```

### 5. Run the Backend & Demo UI
Start FastAPI:
```bash
uvicorn api:app --reload --port 8000
```

In a second terminal, start Streamlit:
```bash
streamlit run app.py
```

### 6. Demo RBAC Live
In the Streamlit sidebar:
1. Select role **`employee`** and ask: *"What is the C-Suite target STI bonus and Double-Trigger Change-in-Control severance?"* → Returns **`Not found in company policy.`** because `exec_compensation.md` is restricted to `["hr", "exec"]`.
2. Switch role to **`hr`** or **`exec`** and ask the same question → Returns the exact bonus percentages, severance terms, policy citation, and verbatim quotes.

### 7. Run Ragas Evaluation
```bash
python -m eval.run_ragas
```
