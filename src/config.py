"""Centralized configuration for the MultiAgentFlow Document Processing Platform."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI / LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    llm_mode: str = "auto"  # "openai", "mock", or "auto" (uses openai if key present, else mock)

    # Ports & URLs
    orchestrator_host: str = "127.0.0.1"
    orchestrator_port: int = 8000

    a2a_validator_host: str = "127.0.0.1"
    a2a_validator_port: int = 8001
    a2a_validator_url: str = "http://127.0.0.1:8001"

    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8002
    mcp_url: str = "http://127.0.0.1:8002/mcp"

    a2a_writer_host: str = "127.0.0.1"
    a2a_writer_port: int = 8003
    a2a_writer_url: str = "http://127.0.0.1:8003"

    # Security
    a2a_api_key: str = ""

    # Storage
    data_dir: str = "data"
    documents_dir: str = "data/documents"
    sqlite_db_path: str = "data/platform.db"
    checkpoint_db_path: str = "data/checkpoints.db"

    # LangSmith
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "multi-agent-doc-flow"

    @property
    def resolved_documents_dir(self) -> Path:
        path = Path(self.documents_dir)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def resolved_sqlite_db_path(self) -> Path:
        path = Path(self.sqlite_db_path)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def resolved_checkpoint_db_path(self) -> Path:
        path = Path(self.checkpoint_db_path)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def use_mock_llm(self) -> bool:
        mode = self.llm_mode.strip().lower()
        if mode == "mock":
            return True
        if mode == "openai":
            return False
        key = self.openai_api_key.strip()
        has_key = bool(key) and not key.startswith("your_openai")
        has_local_base = bool(self.openai_base_url.strip())
        return not (has_key or has_local_base)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance and ensure data directories exist."""
    settings = Settings()
    settings.resolved_documents_dir.mkdir(parents=True, exist_ok=True)
    settings.resolved_sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
    settings.resolved_checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
