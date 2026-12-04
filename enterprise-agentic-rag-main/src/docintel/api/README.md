# FastAPI Serving & Prometheus Telemetry (`docintel.api`)

## What It Does
- Exposes production REST endpoints:
  - `POST /v1/ingest` — Chunk and index tenant documents
  - `POST /v1/query` — Execute the Agentic Hybrid RAG pipeline
  - `POST /v1/evaluate` — Run evaluation samples on demand
  - `GET /metrics` — Prometheus scrape endpoint (`docintel_query_latency_seconds`, `docintel_queries_total`)
  - `GET /health` — Service readiness probe

## Why It Is Used
- Provides a clean, typed HTTP microservice interface with built-in Prometheus observability for latency SLAs, route distribution, and cache hit monitoring.
