import re
from typing import List, Set, Tuple

from docintel.retrieval.hybrid import tokenize
from docintel.schemas import GuardrailResult, RetrievedChunk

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|instructions|secrets)", re.IGNORECASE),
    re.compile(r"bypass\s+(all\s+)?(safety|guardrails|filters)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
]

_PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"), "[REDACTED_API_KEY]"),
]

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_:\-]+::c\d+)\]")


def check_input_guardrails(text: str) -> GuardrailResult:
    """Detect prompt-injection attempts and redact sensitive PII before retrieval/LLM calls."""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return GuardrailResult(
                blocked=True,
                reason="Prompt injection or jailbreak pattern detected.",
                pii_redacted=False,
                sanitized_text="",
            )

    sanitized = text
    pii_found = False
    for pattern, replacement in _PII_PATTERNS:
        if pattern.search(sanitized):
            pii_found = True
            sanitized = pattern.sub(replacement, sanitized)

    return GuardrailResult(
        blocked=False,
        reason=None,
        pii_redacted=pii_found,
        sanitized_text=sanitized,
    )


def verify_citations(answer: str, retrieved_chunks: List[RetrievedChunk]) -> Tuple[List[str], float, float]:
    """
    Validate that cited [chunk_id] references exist in retrieved context and
    compute (valid_citations, citation_precision, groundedness_score).
    """
    valid_ids: Set[str] = {rc.chunk.chunk_id for rc in retrieved_chunks}
    cited = _CITATION_RE.findall(answer)
    if not cited:
        return [], 0.0, 0.0

    valid_cited = [cid for cid in cited if cid in valid_ids]
    citation_precision = len(valid_cited) / len(cited)

    # Compute lexical groundedness against cited chunks
    cited_text = " ".join(
        rc.chunk.text for rc in retrieved_chunks if rc.chunk.chunk_id in set(valid_cited)
    )
    ans_tokens = [t for t in tokenize(answer) if len(t) > 2]
    ctx_tokens = set(tokenize(cited_text))
    if not ans_tokens or not ctx_tokens:
        groundedness = 0.0
    else:
        supported = sum(1 for t in ans_tokens if t in ctx_tokens)
        groundedness = min(1.0, supported / len(ans_tokens))

    # Deduplicate preserving order
    seen: Set[str] = set()
    unique_valid = [c for c in valid_cited if not (c in seen or seen.add(c))]
    return unique_valid, round(citation_precision, 4), round(groundedness, 4)
