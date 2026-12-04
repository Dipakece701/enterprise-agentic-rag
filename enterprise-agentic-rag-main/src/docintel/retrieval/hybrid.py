from collections import Counter
import hashlib
import math
import re
from typing import Dict, List
import numpy as np

from docintel.schemas import DocumentChunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def embed_text(text: str, dim: int = 256) -> np.ndarray:
    """
    Deterministic L2-normalized dense embedding using signed feature hashing
    over unigrams and bigrams. Enables fast, zero-download local/CI execution.
    """
    tokens = tokenize(text)
    if not tokens:
        return np.zeros(dim, dtype=np.float32)

    features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    vec = np.zeros(dim, dtype=np.float32)
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class HybridRetriever:
    """
    Multi-tenant Hybrid Retriever combining:
    1. BM25 sparse lexical retrieval
    2. Dense vector cosine similarity
    3. Reciprocal Rank Fusion (RRF)
    4. Cross-encoder style pairwise reranking
    """

    def __init__(self, dense_dim: int = 256, rrf_k: int = 60) -> None:
        self.dense_dim = dense_dim
        self.rrf_k = rrf_k
        self._chunks_by_tenant: Dict[str, List[DocumentChunk]] = {}
        self._dense_by_tenant: Dict[str, List[np.ndarray]] = {}
        self._tokens_by_tenant: Dict[str, List[List[str]]] = {}

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        for chunk in chunks:
            t_id = chunk.tenant_id
            self._chunks_by_tenant.setdefault(t_id, []).append(chunk)
            self._dense_by_tenant.setdefault(t_id, []).append(embed_text(chunk.text, self.dense_dim))
            self._tokens_by_tenant.setdefault(t_id, []).append(tokenize(chunk.text))
        return len(chunks)

    def tenant_chunk_count(self, tenant_id: str) -> int:
        return len(self._chunks_by_tenant.get(tenant_id, []))

    @staticmethod
    def _bm25_scores(query_tokens: List[str], docs_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(docs_tokens)
        if n_docs == 0 or not query_tokens:
            return np.zeros(n_docs, dtype=np.float64)

        avg_dl = sum(len(d) for d in docs_tokens) / max(n_docs, 1)
        df: Counter[str] = Counter()
        for doc in docs_tokens:
            for term in set(doc):
                df[term] += 1

        scores = np.zeros(n_docs, dtype=np.float64)
        for i, doc in enumerate(docs_tokens):
            dl = len(doc)
            tf = Counter(doc)
            score = 0.0
            for q in query_tokens:
                if q not in tf:
                    continue
                n_q = df[q]
                idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
                freq = tf[q]
                denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1e-6)))
                score += idf * (freq * (k1 + 1.0)) / denom
            scores[i] = score
        return scores

    @staticmethod
    def _rerank_score(query: str, chunk_text: str, rrf_score: float) -> float:
        """Pairwise lexical-semantic reranker combining term coverage, bigram overlap, and RRF prior."""
        q_tokens = tokenize(query)
        c_tokens = tokenize(chunk_text)
        if not q_tokens or not c_tokens:
            return rrf_score

        q_set = set(q_tokens)
        c_set = set(c_tokens)
        unigram_coverage = len(q_set & c_set) / len(q_set)

        q_bigrams = {f"{q_tokens[i]}_{q_tokens[i+1]}" for i in range(len(q_tokens) - 1)}
        c_bigrams = {f"{c_tokens[i]}_{c_tokens[i+1]}" for i in range(len(c_tokens) - 1)}
        bigram_overlap = (len(q_bigrams & c_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

        return round(0.55 * unigram_coverage + 0.25 * bigram_overlap + 0.20 * (rrf_score * 30.0), 6)

    def search(
        self,
        tenant_id: str,
        query: str,
        top_k_candidates: int = 10,
        top_k_final: int = 4,
    ) -> List[RetrievedChunk]:
        chunks = self._chunks_by_tenant.get(tenant_id, [])
        if not chunks:
            return []

        docs_tokens = self._tokens_by_tenant[tenant_id]
        dense_matrix = np.vstack(self._dense_by_tenant[tenant_id])

        q_tokens = tokenize(query)
        q_vec = embed_text(query, self.dense_dim)

        bm25_scores = self._bm25_scores(q_tokens, docs_tokens)
        dense_scores = dense_matrix @ q_vec

        bm25_order = np.argsort(-bm25_scores)
        dense_order = np.argsort(-dense_scores)

        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        rrf_scores = np.zeros(len(chunks), dtype=np.float64)
        for idx in range(len(chunks)):
            rrf_scores[idx] = (1.0 / (self.rrf_k + bm25_ranks[idx])) + (1.0 / (self.rrf_k + dense_ranks[idx]))

        candidate_indices = np.argsort(-rrf_scores)[:top_k_candidates]
        candidates: List[RetrievedChunk] = []
        for idx in candidate_indices:
            i = int(idx)
            rerank = self._rerank_score(query, chunks[i].text, float(rrf_scores[i]))
            candidates.append(
                RetrievedChunk(
                    chunk=chunks[i],
                    bm25_score=round(float(bm25_scores[i]), 4),
                    dense_score=round(float(dense_scores[i]), 4),
                    rrf_score=round(float(rrf_scores[i]), 6),
                    rerank_score=rerank,
                )
            )

        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        return candidates[:top_k_final]
