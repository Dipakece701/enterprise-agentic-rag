# Hybrid Retrieval, RRF & Reranking (`docintel.retrieval`)

## What It Does
- Indexes document chunks per `tenant_id` using both **BM25 sparse lexical scoring** and **L2-normalized dense vector embeddings**.
- Combines both ranked lists via **Reciprocal Rank Fusion (RRF)** (`1 / (k + rank)`).
- Applies a **pairwise reranker** over the top-K candidates using unigram coverage, bigram overlap, and RRF prior.

## Why It Is Used
- Dense vectors excel at semantic paraphrases, while BM25 excels at exact identifiers, acronyms, and error codes (e.g., `AES-256-GCM`, `patronictl`).
- RRF + reranking fuses both signals without requiring fragile score-normalization weights, placing the highest-signal evidence at the top of the LLM context window.
