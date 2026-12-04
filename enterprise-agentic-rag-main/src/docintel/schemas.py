from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    doc_id: str
    tenant_id: str
    title: str
    content: str
    source: str = "internal_kb"


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str
    section_title: str
    text: str
    metadata: Dict[str, str] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: DocumentChunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class QueryRequest(BaseModel):
    tenant_id: str
    query: str
    top_k: int = Field(default=4, ge=1, le=20)
    use_cache: bool = True


class GuardrailResult(BaseModel):
    blocked: bool
    reason: Optional[str] = None
    pii_redacted: bool = False
    sanitized_text: str


class QueryResponse(BaseModel):
    tenant_id: str
    query: str
    sanitized_query: str
    route: Literal["CACHE_HIT", "SIMPLE_LOOKUP", "COMPLEX_MULTI_HOP", "BLOCKED"]
    model_used: str
    answer: str
    citations: List[str]
    groundedness_score: float
    sub_queries: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float
    pii_redacted: bool = False


class EvalSample(BaseModel):
    sample_id: str
    tenant_id: str
    query: str
    expected_doc_ids: List[str]
    expected_keywords: List[str]


class EvalReport(BaseModel):
    total_samples: int
    context_recall_at_k: float
    mrr: float
    avg_faithfulness: float
    avg_citation_precision: float
    p95_latency_ms: float
    passed: bool
    failures: List[str] = Field(default_factory=list)
