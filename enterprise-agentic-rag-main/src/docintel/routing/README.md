# Query Complexity Router & Decomposer (`docintel.routing`)

## What It Does
- **Complexity Classifier (`classify_query_complexity`):** Routes queries to either `SIMPLE_LOOKUP` or `COMPLEX_MULTI_HOP` based on length and multi-hop/comparative markers.
- **Query Decomposer (`decompose_query`):** Splits complex multi-hop questions into 2–3 focused sub-queries for parallel retrieval.

## Why It Is Used
- Simple factoid lookups do not need expensive frontier reasoning models or multi-step retrieval.
- Routing simple queries to fast/cheap models and reserving decomposition for multi-hop questions optimizes both unit cost and p95 latency.
