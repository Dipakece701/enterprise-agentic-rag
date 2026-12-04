# DocIntel — Enterprise Agentic Hybrid RAG & CI/CD Evaluation Platform

**DocIntel** is a production-grade **Enterprise Agentic Hybrid RAG** platform with **automated CI/CD quality regression gates**. It is engineered to solve the core failure modes of enterprise LLM deployments: retrieval misses on exact identifiers, high frontier-LLM API costs, PII/prompt-injection exposure, multi-tenant data leakage, and silent quality regressions after prompt or chunking changes.

---

## Architecture

```mermaid
flowchart LR
    U[User Query] --> GR[1. Input Guardrails<br/>PII Redaction & Injection Check]
    GR --> SC{2. Semantic Cache<br/>Cosine Sim >= 0.92}
    SC -- Hit --> OUT[Return Cached Response]
    SC -- Miss --> RT{3. Complexity Router}
    RT -- Simple Lookup --> RET[4. Hybrid Retrieval<br/>BM25 + Dense + RRF + Rerank]
    RT -- Complex Multi-Hop --> DEC[Agentic Query Decomposer<br/>Parallel Sub-Queries]
    DEC --> RET
    RET --> LLM[5. Grounded Synthesis<br/>Fast or Reasoning Model]
    LLM --> VER[6. Citation & Groundedness<br/>Verification]
    VER --> OUT
    CI[CI/CD Eval Gate<br/>Recall@K, MRR, Faithfulness] --> RET
```

---

## What Each Component Does & Why It Is Used

### 1. Layout-Aware Chunking & Multi-Tenant Ingestion (`src/docintel/ingestion/chunker.py`)
- **What it does:** Splits documents along Markdown/section heading boundaries with configurable character overlap, attaching `tenant_id`, `doc_id`, `section_title`, and `chunk_id` metadata to every chunk.
- **Why it is used:** Naive fixed-size character splitting severs headings from their paragraphs and breaks context. Preserving section titles inside each chunk boosts retrieval precision, while tagging `tenant_id` enforces strict tenant isolation at query time.

### 2. Hybrid Retrieval + RRF + Reranking (`src/docintel/retrieval/hybrid.py`)
- **What it does:** Combines **BM25 sparse lexical search** and **dense vector cosine similarity**, merges rankings via **Reciprocal Rank Fusion (RRF)**, and applies a **pairwise reranker** over the top candidates—strictly filtered by `tenant_id`.
- **Why it is used:** Pure vector search often misses exact product codes, error strings, or acronyms (e.g., `AES-256-GCM`, `patronictl`), whereas pure keyword search misses semantic paraphrases. Hybrid RRF + reranking captures both and pushes the most relevant evidence into the top-K context window.

### 3. Input & Output Guardrails (`src/docintel/guardrails/safety.py`)
- **What it does:**
  - **Input:** Blocks prompt-injection/jailbreak patterns and redacts PII (emails, SSNs, phone numbers, API keys) before any query reaches retrieval or the LLM.
  - **Output:** Extracts inline `[chunk_id]` citations, verifies every cited chunk actually exists in the retrieved context, and computes a groundedness score.
- **Why it is used:** Prevents sensitive customer PII from leaking into external LLM logs/caches and catches fabricated citations or ungrounded hallucinations before responses reach users.

### 4. Semantic Vector Cache (`src/docintel/cache/semantic_cache.py`)
- **What it does:** Caches query embeddings and responses per tenant, returning cached answers when an incoming query exceeds the cosine similarity threshold (`0.92`).
- **Why it is used:** Enterprise knowledge-base traffic is highly repetitive (e.g., HR, IT, SLA lookups). Semantic caching serves repeat or paraphrased queries in `<2 ms` at zero LLM token cost.

### 5. Complexity Router & Agentic Query Decomposition (`src/docintel/routing/router.py` & `src/docintel/agent/orchestrator.py`)
- **What it does:** Classifies queries into `SIMPLE_LOOKUP` (routed to a fast, low-cost model with single-hop retrieval) vs. `COMPLEX_MULTI_HOP` (decomposed into parallel sub-queries, merged across retrieval results, and synthesized by a reasoning model).
- **Why it is used:** Sending every simple factoid lookup to an expensive reasoning model wastes budget and increases p95 latency. Dynamic routing reserves multi-step agentic decomposition for comparative or multi-hop questions.

### 6. Automated CI/CD Evaluation Gate (`src/docintel/evals/evaluator.py` & `scripts/run_eval_gate.py`)
- **What it does:** Runs a golden evaluation dataset (`data/golden_eval.json`) measuring **Context Recall@K**, **Mean Reciprocal Rank (MRR)**, **Faithfulness**, **Citation Precision**, and **p95 Latency**, exiting non-zero if any metric drops below configured thresholds.
- **Why it is used:** In production RAG, changing a chunk size, prompt template, or reranker weight can silently degrade answer quality. Integrating evals into GitHub Actions (`.github/workflows/ci.yml`) blocks regressions before deployment.

### 7. FastAPI Service & Prometheus Observability (`src/docintel/api/app.py`)
- **What it does:** Exposes `/v1/ingest`, `/v1/query`, `/v1/evaluate`, `/health`, and `/metrics` (tracking latency histograms and query counts by route and tenant).
- **Why it is used:** Provides a production-ready microservice interface with real-time visibility into cache hit rates, guardrail blocks, and latency SLAs.

---

## Project Structure

```text
enterprise-agentic-rag/
├── .github/workflows/ci.yml          # GitHub Actions: pytest + CI/CD Eval Gate
├── data/golden_eval.json             # Enterprise KB & golden evaluation dataset
├── docker-compose.yml                # Redis, Qdrant, DocIntel API, Prometheus
├── Dockerfile
├── monitoring/prometheus.yml
├── scripts/run_eval_gate.py          # Automated quality & latency regression gate
├── src/docintel/
│   ├── config.py                     # Pydantic settings & CI/CD gate thresholds
│   ├── schemas.py                    # Typed request, chunk, response, and eval schemas
│   ├── ingestion/chunker.py          # Heading-aware chunker
│   ├── retrieval/hybrid.py           # Multi-tenant BM25 + Dense + RRF + Reranker
│   ├── guardrails/safety.py          # PII redaction, injection check, citation verifier
│   ├── cache/semantic_cache.py       # Tenant-isolated semantic vector cache
│   ├── routing/router.py             # Complexity classifier & query decomposer
│   ├── agent/orchestrator.py         # End-to-end Agentic RAG pipeline + LLM clients
│   ├── evals/evaluator.py            # Recall@K, MRR, Faithfulness, Citation Precision
│   └── api/app.py                    # FastAPI service & Prometheus /metrics
└── tests/                            # Unit & integration test suite
```

---

## Quick Start

1. **Install dependencies:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip.exe install -r requirements.txt
   ```

2. **Run unit & integration tests:**
   ```powershell
   .venv\Scripts\pytest.exe -v
   ```

3. **Run the CI/CD Evaluation Gate:**
   ```powershell
   $env:PYTHONPATH="src"
   .venv\Scripts\python.exe scripts\run_eval_gate.py
   ```

4. **Start the API server:**
   ```powershell
   $env:PYTHONPATH="src"
   .venv\Scripts\uvicorn.exe docintel.api.app:app --host 0.0.0.0 --port 8000
   ```

5. **Production Docker Compose stack (Redis + Qdrant + API + Prometheus):**
   ```bash
   docker compose up --build
   ```

---

## Observed Local CI/CD Eval Gate Output (`scripts/run_eval_gate.py`)
- **Context Recall@K:** `1.0`
- **MRR:** `1.0`
- **Average Faithfulness:** `0.9047`
- **Average Citation Precision:** `1.0`
- **p95 Latency (local deterministic mode):** `1.097 ms`
- **Gate Status:** `PASSED`
