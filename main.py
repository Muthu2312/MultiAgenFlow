"""FastAPI Gateway for the Multi-Agent Document Processing Platform (Port 8000)."""

from __future__ import annotations

import json
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

_PROJECT_ROOT = str(Path(__file__).resolve().parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from orchestrator.graph import DocumentFlowState, orchestrator
from src.config import get_settings

settings = get_settings()
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await orchestrator.initialize()
    yield


app = FastAPI(
    title="MultiAgentFlow Document Processing Platform",
    description="LangGraph Orchestrator + MCP Document Tools + Remote A2A Validation & Writer Agents",
    version="1.0.0",
    lifespan=lifespan,
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_ui():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend UI not found")
    return FileResponse(str(index_file))


class ProcessDocumentRequest(BaseModel):
    question: str = Field(
        default="Analyze this document, extract key entities, and produce a compliance report."
    )
    document_title: str = Field(default="Submitted Document")
    document_text: str = Field(default="")
    file_path: str = Field(default="")
    thread_id: str | None = Field(default=None)
    max_retries: int = Field(default=1, ge=0, le=3)


class ProcessDocumentResponse(BaseModel):
    thread_id: str
    doc_id: str
    doc_type: str
    metrics: dict[str, Any]
    extracted_entities: dict[str, Any]
    rag_context: list[dict[str, Any]]
    analysis: str
    validation_result: dict[str, Any]
    report: str
    final_answer: str
    audit_trail: list[str]
    errors: list[str]


def _to_initial_state(req: ProcessDocumentRequest) -> DocumentFlowState:
    return {
        "thread_id": req.thread_id or f"thr_{uuid.uuid4().hex[:10]}",
        "question": req.question,
        "document_title": req.document_title,
        "document_text": req.document_text,
        "file_path": req.file_path,
        "max_retries": req.max_retries,
        "retry_count": 0,
        "audit_trail": [],
        "errors": [],
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "llm_mode": "mock" if settings.use_mock_llm else f"openai:{settings.openai_model}",
        "mcp_tools_loaded": sorted(orchestrator.mcp_tools.keys()),
    }


@app.get("/agents")
async def discover_ecosystem() -> dict[str, Any]:
    """Discover connected MCP tools and remote A2A Agent Cards."""
    cards: dict[str, Any] = {}
    for name, client in [
        ("validator", orchestrator.validator_a2a),
        ("writer", orchestrator.writer_a2a),
    ]:
        try:
            cards[name] = await client.get_agent_card()
        except Exception as exc:
            cards[name] = {"error": str(exc)}

    return {
        "mcp_url": settings.mcp_url,
        "mcp_tools": sorted(orchestrator.mcp_tools.keys()),
        "a2a_agents": cards,
    }


@app.get("/documents")
async def list_documents(doc_type: str = "", limit: int = 20) -> dict[str, Any]:
    docs = orchestrator.store.list_documents(doc_type=doc_type, limit=limit)
    return {"count": len(docs), "documents": docs}


@app.post("/process", response_model=ProcessDocumentResponse)
async def process_document(req: ProcessDocumentRequest) -> ProcessDocumentResponse:
    if not (req.document_text.strip() or req.file_path.strip() or req.question.strip()):
        raise HTTPException(status_code=400, detail="Provide document_text, file_path, or question.")

    result = await orchestrator.run(_to_initial_state(req), thread_id=req.thread_id)
    return ProcessDocumentResponse(
        thread_id=result.get("thread_id", ""),
        doc_id=result.get("doc_id", ""),
        doc_type=result.get("doc_type", "general"),
        metrics=result.get("metrics", {}),
        extracted_entities=result.get("extracted_entities", {}),
        rag_context=result.get("rag_context", []),
        analysis=result.get("analysis", ""),
        validation_result=result.get("validation_result", {}),
        report=result.get("report", ""),
        final_answer=result.get("final_answer", ""),
        audit_trail=result.get("audit_trail", []),
        errors=result.get("errors", []),
    )


@app.post("/upload")
async def upload_file_only(file: UploadFile = File(...)) -> dict[str, str]:
    """Save an uploaded document into data/documents/ and return its file_path for streaming."""
    safe_name = Path(file.filename or "uploaded.txt").name
    dest = settings.resolved_documents_dir / safe_name
    content = await file.read()
    dest.write_bytes(content)
    return {"file_path": safe_name, "document_title": safe_name}


@app.post("/process/upload", response_model=ProcessDocumentResponse)
async def upload_and_process(
    file: UploadFile = File(...),
    question: str = Form("Analyze this uploaded document and generate a compliance report."),
    thread_id: str | None = Form(None),
) -> ProcessDocumentResponse:
    safe_name = Path(file.filename or "uploaded.txt").name
    dest = settings.resolved_documents_dir / safe_name
    content = await file.read()
    dest.write_bytes(content)

    req = ProcessDocumentRequest(
        question=question,
        document_title=safe_name,
        file_path=safe_name,
        thread_id=thread_id,
    )
    return await process_document(req)


@app.post("/process/stream")
async def stream_process(req: ProcessDocumentRequest) -> StreamingResponse:
    """Stream LangGraph node-by-node updates as Server-Sent Events (SSE)."""
    initial = _to_initial_state(req)
    thread_id = initial["thread_id"]

    async def event_generator():
        yield f"data: {json.dumps({'event': 'started', 'thread_id': thread_id})}\n\n"
        try:
            async for update in orchestrator.stream(initial, thread_id=thread_id):
                for node_name, node_state in update.items():
                    payload = json.dumps(
                        {
                            "event": "node_update",
                            "thread_id": thread_id,
                            "node": node_name,
                            "state": node_state,
                        },
                        default=str,
                    )
                    yield f"data: {payload}\n\n"
            yield f"data: {json.dumps({'event': 'done', 'thread_id': thread_id})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'event': 'error', 'thread_id': thread_id, 'error': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/runs/{thread_id}")
async def get_run_state(thread_id: str) -> dict[str, Any]:
    state = await orchestrator.get_state(thread_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"No state found for thread_id '{thread_id}'")
    return state


if __name__ == "__main__":
    uvicorn.run(app, host=settings.orchestrator_host, port=settings.orchestrator_port)
