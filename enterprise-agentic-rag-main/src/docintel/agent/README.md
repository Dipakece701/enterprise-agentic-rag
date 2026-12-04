# Agentic RAG Orchestrator (`docintel.agent`)

## What It Does
- Coordinates the end-to-end query lifecycle:
  1. Input Guardrails (injection check + PII redaction)
  2. Semantic Cache lookup
  3. Complexity Routing & optional Query Decomposition
  4. Multi-tenant Hybrid Retrieval + RRF + Reranking (merging sub-query hits)
  5. Grounded Answer Synthesis (`LocalDeterministicLLM` for CI/offline or `OpenAICompatibleLLM` for production)
  6. Output Citation & Groundedness Verification

## Why It Is Used
- Decouples orchestration logic from specific LLM providers and retrieval backends, ensuring consistent safety, caching, and citation guarantees across environments.
