"""
Settings.

Two layers, on purpose:

  .env      — machine-specific and secret. Paths, URLs, keys.
  tuning.yaml — behavioural knobs you actually want to fiddle with while
                evaluating retrieval. Reloaded on mtime change so you can
                edit weights without restarting the API.

Anything that never changes per-machine and never gets tuned is a plain
constant in the module that uses it, not a setting.
"""

from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]
TUNING_PATH = Path(__file__).parent / "tuning.yaml"


class Settings(BaseSettings):
    """Environment-backed configuration. Reads the repo-root .env."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    vault_path: Path = Field(default=Path("./vault"), alias="SIG_VAULT_PATH")
    data_dir: Path = Field(default=REPO_ROOT / "backend" / "data", alias="SIG_DATA_DIR")

    qdrant_url: str = Field(default="http://localhost:6333", alias="SIG_QDRANT_URL")
    qdrant_collection: str = Field(default="siglum_chunks", alias="SIG_QDRANT_COLLECTION")

    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="SIG_NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="password", alias="NEO4J_PASSWORD")

    llm_provider: str = Field(default="groq", alias="SIG_LLM_PROVIDER")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    ollama_url: str = Field(default="http://localhost:11434", alias="SIG_OLLAMA_URL")
    extract_model: str = Field(default="openai/gpt-oss-120b", alias="SIG_EXTRACT_MODEL")
    answer_model: str = Field(default="openai/gpt-oss-120b", alias="SIG_ANSWER_MODEL")

    embed_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="SIG_EMBED_MODEL")
    rerank_model: str = Field(default="BAAI/bge-reranker-base", alias="SIG_RERANK_MODEL")

    api_port: int = Field(default=8000, alias="SIG_API_PORT")
    log_level: str = Field(default="INFO", alias="SIG_LOG_LEVEL")

    @property
    def vault(self) -> Path:
        """Vault path resolved against the repo root, so relative values work."""
        path = self.vault_path
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def registry_db(self) -> Path:
        return self.data_dir / "registry.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# ---------------------------------------------------------------------------
# tuning.yaml — hot-reloaded
# ---------------------------------------------------------------------------

_tuning_lock = threading.Lock()
_tuning_cache: dict[str, Any] = {}
_tuning_mtime: float | None = None


def tuning() -> dict[str, Any]:
    """The parsed tuning.yaml, re-read whenever the file changes on disk."""
    global _tuning_cache, _tuning_mtime

    with _tuning_lock:
        try:
            mtime = TUNING_PATH.stat().st_mtime
        except OSError:
            return _tuning_cache

        if mtime != _tuning_mtime:
            try:
                _tuning_cache = yaml.safe_load(TUNING_PATH.read_text("utf-8")) or {}
                _tuning_mtime = mtime
            except Exception:
                pass  # keep the last good copy rather than serving nothing
        return _tuning_cache


def tuned(path: str, default: Any = None) -> Any:
    """Dotted lookup into tuning.yaml, e.g. tuned('retrieval.dense_top_k', 30)."""
    node: Any = tuning()
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
