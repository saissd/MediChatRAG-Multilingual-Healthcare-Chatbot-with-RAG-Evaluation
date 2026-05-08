"""Central configuration. Read from env vars; ship safe defaults for local demo."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Paths
    project_root: Path = Path(__file__).resolve().parents[2]
    corpus_dir: Path = Path(__file__).resolve().parents[2] / "data" / "corpus"
    index_dir: Path = Path(__file__).resolve().parents[2] / "data" / "indices"
    eval_dir: Path = Path(__file__).resolve().parents[2] / "data" / "eval"
    audit_log_path: Path = Path(__file__).resolve().parents[2] / "data" / "audit.log"

    # Retrieval
    embed_model: str = os.getenv("MEDGUIDE_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("MEDGUIDE_RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    chunk_size: int = int(os.getenv("MEDGUIDE_CHUNK_SIZE", "500"))   # words
    chunk_overlap: int = int(os.getenv("MEDGUIDE_CHUNK_OVERLAP", "75"))
    top_k_dense: int = 12
    top_k_sparse: int = 12
    top_k_rerank: int = 5            # final chunks fed to LLM
    rrf_k: int = 60                  # reciprocal rank fusion constant

    # LLM provider
    llm_provider: str = os.getenv("MEDGUIDE_LLM_PROVIDER", "groq")  # groq | ollama | echo
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    llm_temperature: float = float(os.getenv("MEDGUIDE_TEMPERATURE", "0.1"))
    llm_max_tokens: int = int(os.getenv("MEDGUIDE_MAX_TOKENS", "800"))

    # Safety
    enable_phi_redaction: bool = os.getenv("MEDGUIDE_PHI_REDACTION", "1") == "1"
    enable_audit_log: bool = os.getenv("MEDGUIDE_AUDIT_LOG", "1") == "1"


settings = Settings()
