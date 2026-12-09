"""Settings, read from environment variables (and a .env file if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    llm_provider: str = field(default_factory=lambda: _env("SMARTOPS_LLM", "groq"))  # groq | mock
    model: str = field(default_factory=lambda: _env("SMARTOPS_MODEL", "qwen/qwen3.8-27b"))
    base_url: str = field(default_factory=lambda: _env("SMARTOPS_BASE_URL", "https://api.groq.com/openai/v1"))
    api_key_env: str = "GROQ_API_KEY"
    embedder: str = field(default_factory=lambda: _env("SMARTOPS_EMBEDDER", "fastembed"))  # fastembed | hash
    embed_model: str = "BAAI/bge-small-en-v1.5"
    retrieval: str = field(default_factory=lambda: _env("SMARTOPS_RETRIEVAL", "hybrid"))  # vector | bm25 | hybrid
    top_k: int = 5
    rrf_k: int = 60
    max_tool_calls: int = 6
    mcp_transport: str = field(default_factory=lambda: _env("SMARTOPS_MCP", "stdio"))  # stdio | inprocess
    sops_dir: Path = ROOT / "data" / "sops"
    tables_dir: Path = ROOT / "data" / "tables"
