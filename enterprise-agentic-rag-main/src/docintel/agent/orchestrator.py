import time
from typing import Dict, List
import httpx

from docintel.cache.semantic_cache import SemanticCache
from docintel.config import settings
from docintel.guardrails.safety import check_input_guardrails, verify_citations
from docintel.retrieval.hybrid import HybridRetriever
from docintel.routing.router import classify_query_complexity, decompose_query
from docintel.schemas import QueryRequest, QueryResponse, RetrievedChunk


class LocalDeterministicLLM:
    """
    Zero-cost deterministic synthesizer for local dev & CI/CD eval gates.
    Produces concise, strictly cited answers from the top reranked chunks.
    """

    @staticmethod
    def generate(query: str, chunks: List[RetrievedChunk], model_name: str) -> str:
        if not chunks:
            return "No relevant enterprise knowledge base records were found for this query."

        bullets = []
        for rc in chunks[:3]:
            snippet = rc.chunk.text.strip()
            if len(snippet) > 220:
                snippet = snippet[:217].rsplit(" ", 1)[0] + "..."
            bullets.append(f"{snippet} [{rc.chunk.chunk_id}]")

        return f"Based on enterprise documentation ({model_name}): " + " ".join(bullets)


class OpenAICompatibleLLM:
    """Production LLM client supporting OpenAI, vLLM, or any OpenAI-compatible gateway."""

    @staticmethod
    async def generate(query: str, chunks: List[RetrievedChunk], model_name: str) -> str:
        context_block = "\n\n".join(
            f"[{rc.chunk.chunk_id}] ({rc.chunk.section_title}): {rc.chunk.text}"
            for rc in chunks
        )
        prompt = (
            "Answer the user question using ONLY the provided context. "
            "Cite every claim inline using [chunk_id].\n\n"
            f"Context:\n{context_block}\n\nQuestion: {query}"
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{settings.llm_api_base}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]


class AgenticRAGOrchestrator:
    """
    End-to-end Agentic Hybrid RAG pipeline:
    Guardrails -> Semantic Cache -> Complexity Router ->
    (Optional Query Decomposition) -> Hybrid Retrieval (BM25 + Dense + RRF + Rerank) ->
    Grounded Synthesis -> Citation Verification.
    """

    def __init__(self, retriever: HybridRetriever, cache: SemanticCache) -> None:
        self.retriever = retriever
        self.cache = cache

    async def answer_query(self, req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()

        # 1. Input Guardrails (Prompt Injection + PII Redaction)
        guard = check_input_guardrails(req.query)
        if guard.blocked:
            return QueryResponse(
                tenant_id=req.tenant_id,
                query=req.query,
                sanitized_query="",
                route="BLOCKED",
                model_used="guardrail-policy-v1",
                answer=f"Request blocked by safety policy: {guard.reason}",
                citations=[],
                groundedness_score=1.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                pii_redacted=False,
            )

        sanitized_q = guard.sanitized_text

        # 2. Semantic Cache Lookup
        if req.use_cache:
            cached = self.cache.lookup(req.tenant_id, sanitized_q)
            if cached is not None:
                return cached.model_copy(
                    update={
                        "query": req.query,
                        "sanitized_query": sanitized_q,
                        "route": "CACHE_HIT",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "pii_redacted": guard.pii_redacted,
                    }
                )

        # 3. Complexity Routing & Optional Agentic Query Decomposition
        route = classify_query_complexity(sanitized_q)
        if route == "COMPLEX_MULTI_HOP":
            sub_queries = decompose_query(sanitized_q)
            model_name = settings.reasoning_model_name
        else:
            sub_queries = [sanitized_q]
            model_name = settings.fast_model_name

        # 4. Hybrid Retrieval + RRF + Reranking across sub-queries (tenant-isolated)
        merged: Dict[str, RetrievedChunk] = {}
        for sq in sub_queries:
            hits = self.retriever.search(
                tenant_id=req.tenant_id,
                query=sq,
                top_k_candidates=settings.top_k_candidates,
                top_k_final=req.top_k,
            )
            for h in hits:
                cid = h.chunk.chunk_id
                if cid not in merged or h.rerank_score > merged[cid].rerank_score:
                    merged[cid] = h

        final_chunks = sorted(merged.values(), key=lambda c: c.rerank_score, reverse=True)[: req.top_k]

        # 5. Grounded Answer Synthesis
        if settings.llm_provider == "openai_compatible" and settings.llm_api_key:
            answer = await OpenAICompatibleLLM.generate(sanitized_q, final_chunks, model_name)
        else:
            answer = LocalDeterministicLLM.generate(sanitized_q, final_chunks, model_name)

        # 6. Output Citation & Groundedness Verification
        citations, _, groundedness = verify_citations(answer, final_chunks)

        response = QueryResponse(
            tenant_id=req.tenant_id,
            query=req.query,
            sanitized_query=sanitized_q,
            route=route,
            model_used=model_name,
            answer=answer,
            citations=citations,
            groundedness_score=groundedness,
            sub_queries=sub_queries,
            retrieved_chunks=final_chunks,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            pii_redacted=guard.pii_redacted,
        )

        if req.use_cache:
            self.cache.store(req.tenant_id, sanitized_q, response)

        return response
