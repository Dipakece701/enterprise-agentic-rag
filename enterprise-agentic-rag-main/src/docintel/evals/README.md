# Automated CI/CD Evaluation Gate (`docintel.evals`)

## What It Does
- Runs the end-to-end orchestrator against a golden evaluation dataset (`data/golden_eval.json`).
- Computes **Context Recall@K**, **Mean Reciprocal Rank (MRR)**, **Average Faithfulness**, **Citation Precision**, and **p95 Latency**.
- Compares metrics against configured thresholds and fails the CI/CD pipeline (`exit 1`) on regressions.

## Why It Is Used
- Changes to chunk size, retrieval weights, or prompts can silently degrade RAG quality.
- Automated evaluation gates catch retrieval and groundedness regressions before code reaches production.
