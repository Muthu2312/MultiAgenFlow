"""Local LangChain tools used directly inside the LangGraph orchestrator."""

from __future__ import annotations

import json
import math
from langchain_core.tools import tool


@tool
def classify_document_type(text: str) -> str:
    """Classify a document into invoice, contract, policy, technical_spec, or general."""
    lower = text.lower()
    if any(k in lower for k in ("invoice", "amount due", "bill to", "subtotal", "tax")):
        return "invoice"
    if any(k in lower for k in ("agreement", "hereinafter", "obligations", "termination", "party")):
        return "contract"
    if any(k in lower for k in ("compliance", "policy", "shall not", "audit", "governance")):
        return "policy"
    if any(k in lower for k in ("architecture", "endpoint", "api", "latency", "schema", "protocol")):
        return "technical_spec"
    return "general"


@tool
def summarize_metrics(text: str) -> str:
    """Compute basic document metrics: character count, word count, line count, and reading time."""
    words = text.split()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    read_minutes = max(1, math.ceil(len(words) / 200)) if words else 0
    return json.dumps(
        {
            "char_count": len(text),
            "word_count": len(words),
            "non_empty_lines": len(lines),
            "estimated_read_minutes": read_minutes,
        }
    )
