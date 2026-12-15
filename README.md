# DocIntel — Shareable Project Walkthrough & Architecture Brief

> **TL;DR:** DocIntel is an **Enterprise Agentic Hybrid RAG & Automated CI/CD Evaluation Platform** built to solve the real-world production challenges of enterprise LLM systems: retrieval accuracy on technical terms, multi-tenant data isolation, PII/prompt-injection safety, LLM cost/latency optimization, and automated quality regression gates.

---

## 1. The Problem This Project Solves

Most demo RAG apps break in production for five predictable reasons:
1. **Pure vector search misses exact terms** (error codes, SKUs, encryption standards like `AES-256-GCM`, CLI flags like `patronictl`).
2. **Naive chunking destroys document structure**, separating section headings from their content.
3. **Every query hits an expensive frontier LLM**, even simple repeat lookups.
4. **No safety or tenant boundaries**, risking PII leakage, prompt injection, and cross-tenant data exposure.
5. **Silent quality regressions**, where tweaking a prompt, chunk size, or retriever breaks accuracy without anyone noticing until users complain.

**DocIntel** addresses all five with a modular, observable, CI-gated pipeline.

---

## 2. End-to-End Request Lifecycle

```mermaid
flowchart LR
    Q[Incoming Query] --> G[1. Input Guardrails<br/>PII Redaction + Injection Block]
    G --> C{2. Semantic Cache<br/>Cosine Sim >= 0.92}
    C -- Hit --> R[Return Response < 2ms]
    C -- Miss --> RT{3. Complexity Router}
    RT -- Simple Lookup --> H[4. Hybrid Retrieval<br/>BM25 + Dense + RRF + Rerank]
    RT -- Complex Multi-Hop --> D[Agentic Query Decomposer<br/>2-3 Parallel Sub-Queries]
    D --> H
    H --> L[5. Grounded Synthesis<br/>Fast or Reasoning Model]
    L --> V[6. Citation & Groundedness<br/>Verification]
    V --> R
```

### Step-by-Step Walkthrough
1. **Input Guardrails (`src/docintel/guardrails/safety.py`):**
   - Blocks prompt-injection / jailbreak patterns (e.g., *"ignore previous instructions"*, *"reveal system prompt"*).
   - Redacts PII (emails, SSNs, phone numbers, `sk-...` API keys) before any text enters retrieval, caches, or LLM logs.
2. **Tenant-Isolated Semantic Cache (`src/docintel/cache/semantic_cache.py`):**
   - Checks cosine similarity against recent per-tenant query embeddings (`threshold = 0.92`, TTL-backed).
   - Serves repeat or paraphrased queries in `<2 ms` at zero LLM cost.
3. **Complexity Router & Agentic Decomposition (`src/docintel/routing/router.py`):**
   - **Simple lookups** go straight to a fast, low-cost model with single-hop retrieval.
   - **Complex multi-hop / comparative queries** (e.g., *"Compare Platinum SLA vs. Standard SLA"*) are decomposed into focused sub-queries, retrieved in parallel, merged, and routed to a reasoning model.
4. **Hybrid Retrieval + RRF + Reranking (`src/docintel/retrieval/hybrid.py`):**
   - Enforces strict `tenant_id` isolation so Tenant A can never retrieve Tenant B's documents.
   - Runs **BM25 sparse search** + **L2-normalized dense vector search**, fuses both ranked lists via **Reciprocal Rank Fusion (RRF)**, and reranks top candidates using unigram/bigram coverage + RRF prior.
5. **Grounded Synthesis & Output Verification (`src/docintel/agent/orchestrator.py`):**
   - Synthesizes an answer with inline `[chunk_id]` citations (supporting both a zero-cost `LocalDeterministicLLM` for CI/offline testing and `OpenAICompatibleLLM` for production GPT-4o / vLLM / Gemini endpoints).
   - Verifies that every cited `[chunk_id]` actually exists in the retrieved context and scores lexical groundedness.

---

## 3. Automated CI/CD Evaluation Gate

Instead of manual "vibe checks," every code or prompt change is gated by `scripts/run_eval_gate.py` (and `.github/workflows/ci.yml`) against a golden dataset (`data/golden_eval.json`):

| Metric | What It Measures | Verified Local Result |
| :--- | :--- | :--- |
| **Context Recall@K** | Are the right source documents retrieved in top-K? | **1.00** |
| **MRR (Mean Reciprocal Rank)** | How high is the first relevant document ranked? | **1.00** |
| **Average Faithfulness** | Are answer claims grounded in the cited chunks? | **0.9047** |
| **Citation Precision** | Do all `[chunk_id]` citations exist in retrieved context? | **1.00** |
| **p95 Latency** | End-to-end local deterministic query latency | **1.097 ms** |

If any metric drops below configured thresholds (`settings.min_context_recall`, `settings.min_faithfulness`, `settings.min_citation_precision`, `settings.max_p95_latency_ms`), the CI/CD pipeline exits with code `1` and blocks deployment.

---

## 4. Production Stack & Observability

- **API Layer:** FastAPI (`/v1/ingest`, `/v1/query`, `/v1/evaluate`, `/health`, `/metrics`)
- **Telemetry:** Prometheus histograms & counters (`docintel_query_latency_seconds`, `docintel_queries_total` by route & tenant)
- **Infrastructure (`docker-compose.yml`):** Redis (distributed cache), Qdrant (vector store), DocIntel API, Prometheus
- **Automated Tests (`pytest -v`):** 3/3 unit & integration tests passing (tenant isolation, guardrails/cache/routing, API & eval gate)
