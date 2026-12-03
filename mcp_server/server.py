"""FastMCP Document Processing Server (Streamable HTTP on port 8002)."""

from __future__ import annotations

import ast
import json
import operator
import re
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.config import get_settings
from src.storage.doc_store import DocumentStore, seed_default_knowledge_base

settings = get_settings()
store = DocumentStore()
seed_default_knowledge_base(store)

mcp = FastMCP(
    "Document Processing MCP Server",
    host=settings.mcp_host,
    port=settings.mcp_port,
)

_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("Unsupported mathematical expression")


@mcp.tool()
def ingest_document(
    title: str,
    content: str,
    doc_type: str = "general",
    metadata_json: str = "{}",
) -> str:
    """Ingest and index a document into the SQLite RAG knowledge base."""
    try:
        metadata = json.loads(metadata_json) if metadata_json else {}
    except json.JSONDecodeError:
        metadata = {"raw_metadata": metadata_json}
    result = store.ingest_document(title=title, content=content, doc_type=doc_type, metadata=metadata)
    return json.dumps(result, indent=2)


@mcp.tool()
def parse_local_file(file_path: str) -> str:
    """Safely parse a local document (.txt, .md, .json, .csv, .pdf) from data/documents."""
    docs_root = settings.resolved_documents_dir.resolve()
    candidate = Path(file_path)
    target = (docs_root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    if docs_root not in target.parents and target != docs_root:
        return json.dumps({"error": f"Access denied: path must reside inside {docs_root}"})
    if not target.exists() or not target.is_file():
        return json.dumps({"error": f"File not found: {target.name}"})

    suffix = target.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(target))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            return json.dumps({"error": f"Failed to parse PDF: {exc}"})
    elif suffix in {".txt", ".md", ".json", ".csv", ".log"}:
        text = target.read_text(encoding="utf-8", errors="replace")
    else:
        return json.dumps({"error": f"Unsupported file extension: {suffix}"})

    return json.dumps(
        {
            "file_name": target.name,
            "char_count": len(text),
            "content": text,
        },
        indent=2,
    )


@mcp.tool()
def search_knowledge(query: str, top_k: int = 4) -> str:
    """Search indexed document chunks and policies using TF-IDF retrieval."""
    matches = store.search_chunks(query=query, top_k=max(1, min(top_k, 10)))
    if not matches:
        return json.dumps({"matches": [], "message": "No relevant chunks found."})
    return json.dumps({"matches": matches}, indent=2)


@mcp.tool()
def query_document_store(doc_id: str = "", doc_type: str = "", limit: int = 10) -> str:
    """Query stored documents by doc_id or list documents filtered by doc_type."""
    if doc_id:
        doc = store.get_document(doc_id)
        return json.dumps(doc or {"error": f"Document {doc_id} not found"}, indent=2)
    docs = store.list_documents(doc_type=doc_type, limit=max(1, min(limit, 50)))
    return json.dumps({"documents": docs, "count": len(docs)}, indent=2)


@mcp.tool()
def extract_structured_entities(text: str) -> str:
    """Extract dates, emails, monetary amounts, percentages, and document IDs from text."""
    emails = sorted(set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)))
    amounts = sorted(set(re.findall(r"\$\s?\d[\d,]*(?:\.\d{1,2})?", text)))
    percentages = sorted(set(re.findall(r"\b\d+(?:\.\d+)?%", text)))
    dates = sorted(
        set(
            re.findall(
                r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
                text,
            )
        )
    )
    return json.dumps(
        {
            "emails": emails,
            "monetary_amounts": amounts,
            "percentages": percentages,
            "dates": dates,
        },
        indent=2,
    )


@mcp.tool()
def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression (e.g., invoice totals or tax calculations)."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast(tree)
        return json.dumps({"expression": expression, "result": result})
    except Exception as exc:
        return json.dumps({"expression": expression, "error": str(exc)})


@mcp.resource("docs://catalog")
def get_catalog() -> str:
    """Return a JSON catalog of all ingested documents."""
    return json.dumps(store.list_documents(limit=50), indent=2)


@mcp.resource("docs://document/{doc_id}")
def get_document_resource(doc_id: str) -> str:
    """Return the full content and metadata of a specific document."""
    doc = store.get_document(doc_id)
    return json.dumps(doc or {"error": "Document not found"}, indent=2)


@mcp.prompt()
def document_analysis_prompt(doc_type: str = "general") -> str:
    """Reusable MCP prompt template for structured document analysis."""
    return (
        f"You are analyzing a '{doc_type}' document. "
        "Extract key entities, financial figures, dates, obligations, and compliance risks. "
        "Cite only facts present in the source document or retrieved policy chunks."
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
