"""CI/CD Evaluation Gate: ingests enterprise KB, runs golden evals, and exits non-zero on regression."""

import asyncio
import json
import sys

from docintel.agent.orchestrator import AgenticRAGOrchestrator
from docintel.cache.semantic_cache import SemanticCache
from docintel.config import settings
from docintel.evals.evaluator import run_evaluation
from docintel.ingestion.chunker import chunk_document
from docintel.retrieval.hybrid import HybridRetriever
from docintel.schemas import DocumentInput, EvalSample


async def main() -> int:
    payload = json.loads(settings.golden_dataset_path.read_text(encoding="utf-8"))
    docs = [DocumentInput.model_validate(d) for d in payload["documents"]]
    samples = [EvalSample.model_validate(s) for s in payload["eval_samples"]]

    retriever = HybridRetriever(dense_dim=settings.dense_dim, rrf_k=settings.rrf_k)
    for doc in docs:
        chunks = chunk_document(
            doc,
            chunk_size=settings.chunk_size_chars,
            chunk_overlap=settings.chunk_overlap_chars,
        )
        retriever.add_chunks(chunks)

    cache = SemanticCache(
        similarity_threshold=settings.semantic_cache_threshold,
        ttl_seconds=settings.semantic_cache_ttl_seconds,
        dim=settings.dense_dim,
    )
    orchestrator = AgenticRAGOrchestrator(retriever, cache)

    report = await run_evaluation(orchestrator, samples, top_k=settings.top_k_final)
    print(json.dumps(report.model_dump(), indent=2))

    if not report.passed:
        print(f"CI/CD EVAL GATE FAILED: {report.failures}", file=sys.stderr)
        return 1

    print("CI/CD EVAL GATE PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
