import re
from typing import List, Literal

_COMPLEX_MARKERS = [
    "compare",
    "difference between",
    "versus",
    " vs ",
    "how does",
    "why does",
    "impact",
    "step by step",
    "architecture",
    "trade-off",
    "tradeoff",
    " and also ",
    ";",
]


def classify_query_complexity(query: str) -> Literal["SIMPLE_LOOKUP", "COMPLEX_MULTI_HOP"]:
    """
    Lightweight cost/latency router: routes simple factoid lookups to fast single-hop
    models and multi-part reasoning queries to the agentic planner.
    """
    q_lower = query.lower()
    if len(query.split()) > 16:
        return "COMPLEX_MULTI_HOP"
    if any(marker in q_lower for marker in _COMPLEX_MARKERS):
        return "COMPLEX_MULTI_HOP"
    if " and " in q_lower and len(query.split()) > 8:
        return "COMPLEX_MULTI_HOP"
    return "SIMPLE_LOOKUP"


def decompose_query(query: str) -> List[str]:
    """Decompose a complex multi-hop query into focused sub-queries for parallel retrieval."""
    parts = re.split(r"\s+(?:and also|and|versus|vs\.?|;)\s+", query, flags=re.IGNORECASE)
    cleaned = [p.strip(" ?.") for p in parts if len(p.strip()) > 4]
    if len(cleaned) <= 1:
        return [query]
    return cleaned[:3]
