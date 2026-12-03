"""LLM factory supporting OpenAI (ChatOpenAI) and deterministic mock fallback."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from src.config import get_settings


def get_chat_model(temperature: float = 0.1) -> BaseChatModel | None:
    """Return a configured ChatOpenAI instance, or None when running in mock mode."""
    settings = get_settings()
    if settings.use_mock_llm:
        return None
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=temperature,
    )
