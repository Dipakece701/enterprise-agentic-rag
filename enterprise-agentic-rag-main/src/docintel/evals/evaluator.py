from typing import List
import numpy as np

from docintel.agent.orchestrator import AgenticRAGOrchestrator
from docintel.config import settings
from docintel.guardrails.safety import verify_citations
from docintel.schemas import EvalReport, EvalSample, QueryRequest


async def run_evaluation(
    orchestrator: AgenticRAGOrchestrator,
    samples: List[EvalSample],
    top_k: int = 4,
) -> EvalReport:
    """
    Evaluate RAG retrieval and generation quality across a golden dataset
    and enforce CI/CD quality & latency regression gates.
    """
    recalls: List[float] = []
    reciprocal_ranks: List[float] = []
    faithfulness_scores: List[float] = []
    citation_precisions: List[float] = []
    latencies: List[float] = []

    for sample in samples:
        resp = await orchestrator.answer_query(
            QueryRequest(
                tenant_id=sample.tenant_id,
                query=sample.query,
                top_k=top_k,
                use_cache=False,
            )
        )
        latencies.append(resp.latency_ms)

        retrieved_doc_ids = [rc.chunk.doc_id for rc in resp.retrieved_chunks]
        expected_set = set(sample.expected_doc_ids)

        # Context Recall@K
        hits = sum(1 for doc_id in expected_set if doc_id in retrieved_doc_ids)
        recalls.append(hits / max(len(expected_set), 1))

        # Mean Reciprocal Rank (MRR)
        rr = 0.0
        for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
            if doc_id in expected_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        # Citation precision & faithfulness
        _, cit_prec, groundedness = verify_citations(resp.answer, resp.retrieved_chunks)
        citation_precisions.append(cit_prec)
        faithfulness_scores.append(groundedness)

    avg_recall = round(float(np.mean(recalls)) if recalls else 0.0, 4)
    avg_mrr = round(float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0, 4)
    avg_faith = round(float(np.mean(faithfulness_scores)) if faithfulness_scores else 0.0, 4)
    avg_cit = round(float(np.mean(citation_precisions)) if citation_precisions else 0.0, 4)
    p95_lat = round(float(np.percentile(latencies, 95)) if latencies else 0.0, 3)

    failures: List[str] = []
    if avg_recall < settings.min_context_recall:
        failures.append(f"context_recall_at_k {avg_recall} < {settings.min_context_recall}")
    if avg_faith < settings.min_faithfulness:
        failures.append(f"avg_faithfulness {avg_faith} < {settings.min_faithfulness}")
    if avg_cit < settings.min_citation_precision:
        failures.append(f"avg_citation_precision {avg_cit} < {settings.min_citation_precision}")
    if p95_lat > settings.max_p95_latency_ms:
        failures.append(f"p95_latency_ms {p95_lat} > {settings.max_p95_latency_ms}")

    return EvalReport(
        total_samples=len(samples),
        context_recall_at_k=avg_recall,
        mrr=avg_mrr,
        avg_faithfulness=avg_faith,
        avg_citation_precision=avg_cit,
        p95_latency_ms=p95_lat,
        passed=len(failures) == 0,
        failures=failures,
    )
