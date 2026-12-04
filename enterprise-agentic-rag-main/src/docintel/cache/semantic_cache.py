import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from docintel.retrieval.hybrid import embed_text
from docintel.schemas import QueryResponse


class SemanticCache:
    """
    Tenant-isolated semantic vector cache.

    Serves repeat or semantically equivalent queries in <2ms without
    invoking retrieval or LLM generation.
    """

    def __init__(self, similarity_threshold: float = 0.92, ttl_seconds: int = 3600, dim: int = 256) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.dim = dim
        # tenant_id -> list of (timestamp, embedding, QueryResponse)
        self._entries: Dict[str, List[Tuple[float, np.ndarray, QueryResponse]]] = {}

    def lookup(self, tenant_id: str, query: str) -> Optional[QueryResponse]:
        entries = self._entries.get(tenant_id, [])
        if not entries:
            return None

        now = time.time()
        valid_entries = [(ts, vec, resp) for ts, vec, resp in entries if (now - ts) <= self.ttl_seconds]
        self._entries[tenant_id] = valid_entries
        if not valid_entries:
            return None

        q_vec = embed_text(query, self.dim)
        best_sim = -1.0
        best_resp: Optional[QueryResponse] = None
        for _, vec, resp in valid_entries:
            sim = float(np.dot(q_vec, vec))
            if sim > best_sim:
                best_sim = sim
                best_resp = resp

        if best_resp is not None and best_sim >= self.similarity_threshold:
            return best_resp
        return None

    def store(self, tenant_id: str, query: str, response: QueryResponse) -> None:
        q_vec = embed_text(query, self.dim)
        self._entries.setdefault(tenant_id, []).append((time.time(), q_vec, response))
