# Semantic Vector Cache (`docintel.cache`)

## What It Does
- Stores tenant-isolated query embeddings and their corresponding `QueryResponse` objects with TTL expiration.
- Computes cosine similarity against incoming sanitized queries and returns cached responses when similarity `>= 0.92`.

## Why It Is Used
- Enterprise knowledge-base queries are highly repetitive.
- Serving repeat or paraphrased queries from the semantic cache cuts response latency to `<2 ms` and eliminates redundant LLM token costs.
