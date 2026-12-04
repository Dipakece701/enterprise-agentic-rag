from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for local/CI and production distributed modes."""

    model_config = SettingsConfigDict(env_prefix="DOCINTEL_", env_file=".env", extra="ignore")

    mode: Literal["local", "production"] = "local"
    llm_provider: Literal["local_deterministic", "openai_compatible"] = "local_deterministic"
    llm_api_base: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    fast_model_name: str = "gpt-4o-mini"
    reasoning_model_name: str = "gpt-4o"

    # Retrieval & Reranking
    chunk_size_chars: int = 450
    chunk_overlap_chars: int = 80
    dense_dim: int = 256
    rrf_k: int = 60
    top_k_candidates: int = 10
    top_k_final: int = 4

    # Semantic Cache
    redis_url: str = "redis://localhost:6379/0"
    semantic_cache_threshold: float = 0.92
    semantic_cache_ttl_seconds: int = 3600

    # CI/CD Eval Gate Thresholds
    min_context_recall: float = 0.80
    min_faithfulness: float = 0.85
    min_citation_precision: float = 0.80
    max_p95_latency_ms: float = 250.0
    golden_dataset_path: Path = Path("data/golden_eval.json")


settings = Settings()
