"""Standalone Ragas evaluation script (Context Precision, Context Recall, Faithfulness, Answer Relevance)."""

import asyncio
import json
import os
from pathlib import Path

from google import genai
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import GoogleEmbeddings
from ragas.llms import llm_factory

try:
    from ragas.metrics.collections import (
        ContextPrecision,
        Faithfulness,
        LLMContextRecall,
        ResponseRelevancy,
    )
except ImportError:  # pragma: no cover
    from ragas.metrics import (
        ContextPrecision,
        Faithfulness,
        LLMContextRecall,
        ResponseRelevancy,
    )

from src.config import PROJECT_ROOT, get_settings
from src.graph.workflow import run_policy_query
from src.retrieval.retriever import PolicyRetriever

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_dataset.json"


async def collect_eval_samples() -> list[dict]:
    """Run each golden Q&A item through the policy RAG pipeline and collect contexts + answers."""
    dataset_raw = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    retriever = PolicyRetriever()
    samples: list[dict] = []

    for idx, item in enumerate(dataset_raw, start=1):
        question = item["question"]
        role = item.get("user_role", "employee")
        reference = item["ground_truth"]

        print(f"[{idx}/{len(dataset_raw)}] Evaluating (role={role}): {question}")
        parents = retriever.retrieve(query=question, user_role=role)
        retrieved_contexts = [p["text"] for p in parents] or ["No authorized context retrieved."]

        rag_resp = await run_policy_query(query=question, user_role=role)
        samples.append(
            {
                "user_input": question,
                "retrieved_contexts": retrieved_contexts,
                "response": rag_resp.result.answer,
                "reference": reference,
            }
        )

    return samples


def main() -> None:
    settings = get_settings()
    if settings.google_api_key:
        os.environ.setdefault("GOOGLE_API_KEY", settings.google_api_key)
        os.environ.setdefault("GEMINI_API_KEY", settings.google_api_key)

    samples = asyncio.run(collect_eval_samples())
    eval_dataset = EvaluationDataset.from_list(samples)

    client = genai.Client(api_key=settings.google_api_key)
    evaluator_llm = llm_factory(settings.llm_model, provider="google", client=client)
    evaluator_embeddings = GoogleEmbeddings(
        client=client,
        model=settings.embedding_model,
    )

    metrics = [
        ContextPrecision(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    ]

    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
    )
    print("\n=== Ragas Evaluation Summary ===")
    print(result)

    out_path = PROJECT_ROOT / "eval" / "last_results.json"
    try:
        df = result.to_pandas()
        out_path.write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
        print(f"\nSaved detailed per-question scores to {out_path}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
