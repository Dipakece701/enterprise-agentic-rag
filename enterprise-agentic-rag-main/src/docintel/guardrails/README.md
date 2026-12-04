# Input & Output Guardrails (`docintel.guardrails`)

## What It Does
- **Input Guardrails (`check_input_guardrails`):** Detects prompt-injection/jailbreak patterns and redacts PII (emails, SSNs, phone numbers, API keys) before retrieval or LLM execution.
- **Output Guardrails (`verify_citations`):** Extracts inline `[chunk_id]` citations from generated answers, verifies that every cited ID exists in the retrieved context, and computes a lexical groundedness score.

## Why It Is Used
- Prevents sensitive customer PII from leaking into external LLM APIs, caches, or logs.
- Blocks adversarial prompt injections and detects fabricated citations or ungrounded hallucinations before answers are returned to users.
