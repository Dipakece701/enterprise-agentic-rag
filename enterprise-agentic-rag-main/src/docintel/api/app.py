from contextlib import asynccontextmanager
from typing import Dict, List
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from docintel.agent.orchestrator import AgenticRAGOrchestrator
from docintel.cache.semantic_cache import SemanticCache
from docintel.config import settings
from docintel.evals.evaluator import run_evaluation
from docintel.ingestion.chunker import chunk_document
from docintel.retrieval.hybrid import HybridRetriever
from docintel.schemas import DocumentInput, EvalReport, EvalSample, QueryRequest, QueryResponse

QUERY_LATENCY = Histogram(
    "docintel_query_latency_seconds",
    "End-to-end Agentic Hybrid RAG query latency",
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
QUERIES_TOTAL = Counter(
    "docintel_queries_total",
    "Total RAG queries by route and tenant",
    ["route", "tenant_id"],
)


class AppState:
    retriever: HybridRetriever
    cache: SemanticCache
    orchestrator: AgenticRAGOrchestrator


state = AppState()


def init_app_state() -> None:
    state.retriever = HybridRetriever(dense_dim=settings.dense_dim, rrf_k=settings.rrf_k)
    state.cache = SemanticCache(
        similarity_threshold=settings.semantic_cache_threshold,
        ttl_seconds=settings.semantic_cache_ttl_seconds,
        dim=settings.dense_dim,
    )
    state.orchestrator = AgenticRAGOrchestrator(state.retriever, state.cache)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_app_state()
    yield


app = FastAPI(
    title="DocIntel — Enterprise Agentic Hybrid RAG & Eval Platform",
    version="0.1.0",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "mode": settings.mode, "llm_provider": settings.llm_provider}


@app.post("/v1/ingest")
async def ingest_documents(docs: List[DocumentInput]) -> Dict[str, int]:
    total_chunks = 0
    for doc in docs:
        chunks = chunk_document(
            doc,
            chunk_size=settings.chunk_size_chars,
            chunk_overlap=settings.chunk_overlap_chars,
        )
        total_chunks += state.retriever.add_chunks(chunks)
    return {"documents_ingested": len(docs), "chunks_indexed": total_chunks}


@app.post("/v1/query", response_model=QueryResponse)
async def query_rag(req: QueryRequest) -> QueryResponse:
    resp = await state.orchestrator.answer_query(req)
    QUERY_LATENCY.observe(resp.latency_ms / 1000.0)
    QUERIES_TOTAL.labels(route=resp.route, tenant_id=resp.tenant_id).inc()
    return resp


@app.post("/v1/evaluate", response_model=EvalReport)
async def evaluate_rag(samples: List[EvalSample]) -> EvalReport:
    return await run_evaluation(state.orchestrator, samples, top_k=settings.top_k_final)


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
