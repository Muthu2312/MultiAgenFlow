"""LLM factory supporting OpenAI (ChatOpenAI) and deterministic mock fallback."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from src.config import get_settings


def get_chat_model(temperature: float = 0.1) -> BaseChatModel | None:
    """Return a configured ChatOpenAI (or OpenAI-compatible free provider) instance, or None in mock mode."""
    settings = get_settings()
    if settings.use_mock_llm:
        return None
    kwargs: dict = {
        "model": settings.openai_model,
        "api_key": settings.openai_api_key or "ollama",
        "temperature": temperature,
    }
    if settings.openai_base_url.strip():
        kwargs["base_url"] = settings.openai_base_url.strip()
    return ChatOpenAI(**kwargs)
