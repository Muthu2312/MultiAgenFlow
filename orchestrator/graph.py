"""LangGraph Document Processing Orchestrator combining MCP tools, local tools, and A2A agents."""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent

from orchestrator.a2a_client import A2AClient
from orchestrator.tools import classify_document_type, summarize_metrics
from src.config import get_settings
from src.llm_factory import get_chat_model
from src.storage.doc_store import DocumentStore


class DocumentFlowState(TypedDict, total=False):
    thread_id: str
    question: str
    document_title: str
    document_text: str
    file_path: str
    doc_type: str
    doc_id: str
    metrics: dict[str, Any]
    extracted_entities: dict[str, Any]
    rag_context: list[dict[str, Any]]
    analysis: str
    validation_result: dict[str, Any]
    validation_passed: bool
    retry_count: int
    max_retries: int
    report: str
    final_answer: str
    audit_trail: list[str]
    errors: list[str]


def _extract_tool_text(result: Any) -> str:
    """Normalize MCP tool return values (str, list of content blocks, etc.) to text."""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return json.dumps(result)


class DocumentOrchestrator:
    """Stateful LangGraph orchestrator for end-to-end document processing."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.store = DocumentStore()
        self.mcp_client: MultiServerMCPClient | None = None
        self.mcp_tools: dict[str, Any] = {}
        self.validator_a2a = A2AClient(self.settings.a2a_validator_url)
        self.writer_a2a = A2AClient(self.settings.a2a_writer_url)
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    async def initialize(self) -> None:
        """Connect to the MCP server and discover available tools."""
        try:
            self.mcp_client = MultiServerMCPClient(
                {
                    "doc_tools": {
                        "transport": "streamable_http",
                        "url": self.settings.mcp_url,
                    }
                }
            )
            tools = await self.mcp_client.get_tools()
            self.mcp_tools = {t.name: t for t in tools}
        except Exception as exc:
            # Allow graceful startup even if MCP server starts slightly later
            self.mcp_tools = {}
            print(f"[Orchestrator] Warning: MCP discovery deferred ({exc})")

    async def _ensure_mcp_tools(self) -> dict[str, Any]:
        if not self.mcp_tools:
            await self.initialize()
        return self.mcp_tools

    async def _call_mcp_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        tools = await self._ensure_mcp_tools()
        tool = tools.get(name)
        if tool is None:
            raise RuntimeError(f"MCP tool '{name}' is not available")
        raw = await tool.ainvoke(args)
        text = _extract_tool_text(raw)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}

    async def intake_node(self, state: DocumentFlowState) -> dict[str, Any]:
        """Step 1: Load file if needed, classify document type, compute metrics, and ingest via MCP."""
        thread_id = state.get("thread_id") or f"thr_{uuid.uuid4().hex[:10]}"
        audit = list(state.get("audit_trail") or [])
        errors = list(state.get("errors") or [])
        doc_text = (state.get("document_text") or "").strip()
        file_path = (state.get("file_path") or "").strip()
        title = (state.get("document_title") or "").strip() or (file_path or "Submitted Document")

        if not doc_text and file_path:
            try:
                parsed = await self._call_mcp_tool("parse_local_file", {"file_path": file_path})
                if "error" in parsed:
                    errors.append(parsed["error"])
                else:
                    doc_text = parsed.get("content", "")
                    audit.append(f"MCP parse_local_file loaded {file_path}")
            except Exception as exc:
                errors.append(f"MCP parse_local_file failed: {exc}")

        if not doc_text:
            doc_text = state.get("question", "")

        doc_type = classify_document_type.invoke({"text": doc_text})
        metrics = json.loads(summarize_metrics.invoke({"text": doc_text}))

        doc_id = ""
        try:
            ingested = await self._call_mcp_tool(
                "ingest_document",
                {
                    "title": title,
                    "content": doc_text,
                    "doc_type": doc_type,
                    "metadata_json": json.dumps({"thread_id": thread_id, "metrics": metrics}),
                },
            )
            doc_id = ingested.get("doc_id", "")
            audit.append(f"MCP ingest_document stored {doc_id} ({doc_type})")
        except Exception as exc:
            # Fallback to local store if MCP server is offline
            ingested = self.store.ingest_document(title=title, content=doc_text, doc_type=doc_type)
            doc_id = ingested["doc_id"]
            audit.append(f"Fallback local ingest stored {doc_id} (MCP unavailable: {exc})")

        self.store.log_audit(thread_id, "intake", "completed", doc_id=doc_id, details={"doc_type": doc_type})
        return {
            "thread_id": thread_id,
            "document_title": title,
            "document_text": doc_text,
            "doc_type": doc_type,
            "doc_id": doc_id,
            "metrics": metrics,
            "retry_count": state.get("retry_count", 0),
            "max_retries": state.get("max_retries", 1),
            "audit_trail": audit,
            "errors": errors,
        }

    async def extraction_rag_node(self, state: DocumentFlowState) -> dict[str, Any]:
        """Step 2: Extract structured entities and retrieve relevant RAG chunks via MCP."""
        audit = list(state.get("audit_trail") or [])
        doc_text = state.get("document_text", "")
        query = f"{state.get('question', '')} {state.get('doc_type', '')} {doc_text[:300]}".strip()

        entities: dict[str, Any] = {}
        rag_matches: list[dict[str, Any]] = []

        try:
            entities = await self._call_mcp_tool("extract_structured_entities", {"text": doc_text})
            audit.append("MCP extract_structured_entities completed")
        except Exception as exc:
            audit.append(f"MCP extract_structured_entities skipped ({exc})")

        try:
            rag_resp = await self._call_mcp_tool("search_knowledge", {"query": query, "top_k": 4})
            rag_matches = rag_resp.get("matches", [])
            audit.append(f"MCP search_knowledge returned {len(rag_matches)} chunks")
        except Exception:
            rag_matches = self.store.search_chunks(query=query, top_k=4)
            audit.append(f"Fallback local search_chunks returned {len(rag_matches)} chunks")

        return {
            "extracted_entities": entities,
            "rag_context": rag_matches,
            "audit_trail": audit,
        }

    async def analysis_node(self, state: DocumentFlowState) -> dict[str, Any]:
        """Step 3: Analyze document using OpenAI (+ ReAct MCP tools if available) or deterministic fallback."""
        audit = list(state.get("audit_trail") or [])
        llm = get_chat_model(temperature=0.1)
        question = state.get("question", "Analyze this document.")
        doc_text = state.get("document_text", "")
        entities = state.get("extracted_entities", {})
        rag_context = state.get("rag_context", [])
        prior_validation = state.get("validation_result") or {}
        feedback = ""
        if prior_validation and not prior_validation.get("passed", True):
            feedback = f"\nPrevious validation issues to fix: {prior_validation.get('issues', [])}"

        if llm is not None:
            tools = list(self.mcp_tools.values()) + [classify_document_type, summarize_metrics]
            prompt = (
                f"User Request: {question}\n"
                f"Document Title: {state.get('document_title')}\n"
                f"Document Type: {state.get('doc_type')}\n"
                f"Extracted Entities: {json.dumps(entities)}\n"
                f"Retrieved RAG Context: {json.dumps(rag_context[:3])}\n"
                f"{feedback}\n\n"
                f"Document Content:\n{doc_text[:5000]}"
            )
            try:
                if tools:
                    agent = create_react_agent(llm, tools)
                    result = await agent.ainvoke(
                        {"messages": [HumanMessage(content=prompt)]}
                    )
                    analysis = str(result["messages"][-1].content)
                    audit.append("LangGraph ReAct agent (OpenAI + MCP tools) generated analysis")
                else:
                    resp = await llm.ainvoke(
                        [
                            SystemMessage(content="Analyze the document accurately and concisely."),
                            HumanMessage(content=prompt),
                        ]
                    )
                    analysis = str(resp.content)
                    audit.append("OpenAI LLM generated analysis")
            except Exception as exc:
                analysis = self._fallback_analysis(state, feedback)
                audit.append(f"Fallback analysis used ({exc})")
        else:
            analysis = self._fallback_analysis(state, feedback)
            audit.append("Deterministic mock analysis generated (LLM_MODE=mock)")

        return {"analysis": analysis, "audit_trail": audit}

    def _fallback_analysis(self, state: DocumentFlowState, feedback: str = "") -> str:
        entities = state.get("extracted_entities", {})
        rag_titles = [m.get("title", "") for m in state.get("rag_context", [])]
        metrics = state.get("metrics", {})
        return (
            f"Document '{state.get('document_title')}' classified as '{state.get('doc_type')}'. "
            f"Metrics: {metrics.get('word_count', 0)} words. "
            f"Key entities: amounts={entities.get('monetary_amounts', [])}, "
            f"dates={entities.get('dates', [])}, emails={entities.get('emails', [])}. "
            f"Supporting RAG sources: {sorted(set(rag_titles))}. "
            f"Request addressed: {state.get('question', '')}. {feedback}"
        ).strip()

    async def a2a_validation_node(self, state: DocumentFlowState) -> dict[str, Any]:
        """Step 4: Delegate compliance & factual validation to Remote A2A Validation Agent."""
        audit = list(state.get("audit_trail") or [])
        errors = list(state.get("errors") or [])
        payload_data = {
            "doc_type": state.get("doc_type", "general"),
            "analysis": state.get("analysis", ""),
            "extracted_entities": state.get("extracted_entities", {}),
        }

        try:
            task = await self.validator_a2a.send_message(
                text=state.get("analysis", ""),
                data=payload_data,
            )
            validation_data: dict[str, Any] = {"passed": True, "score": 0.85, "issues": [], "warnings": []}
            for art in task.get("artifacts", []):
                for part in art.get("parts", []):
                    if part.get("kind") == "data":
                        validation_data = part.get("data", validation_data)
            passed = bool(validation_data.get("passed", True))
            retry_count = state.get("retry_count", 0) + (0 if passed else 1)
            audit.append(
                f"A2A Validation Agent ({task.get('id')}) -> passed={passed}, score={validation_data.get('score')}"
            )
            return {
                "validation_result": validation_data,
                "validation_passed": passed,
                "retry_count": retry_count,
                "audit_trail": audit,
            }
        except Exception as exc:
            errors.append(f"A2A Validation Agent unreachable: {exc}")
            audit.append(f"A2A Validation skipped due to error: {exc}")
            return {
                "validation_result": {"passed": True, "score": 0.0, "warnings": [str(exc)]},
                "validation_passed": True,
                "audit_trail": audit,
                "errors": errors,
            }

    def route_after_validation(self, state: DocumentFlowState) -> str:
        """Conditional edge: retry analysis if validation failed and retries remain."""
        if not state.get("validation_passed", True) and state.get("retry_count", 0) <= state.get("max_retries", 1):
            return "retry_analysis"
        return "write_report"

    async def a2a_writer_node(self, state: DocumentFlowState) -> dict[str, Any]:
        """Step 5: Delegate final report generation to Remote A2A Report Writer Agent."""
        audit = list(state.get("audit_trail") or [])
        errors = list(state.get("errors") or [])
        payload_data = {
            "title": state.get("document_title"),
            "doc_type": state.get("doc_type"),
            "analysis": state.get("analysis"),
            "extracted_entities": state.get("extracted_entities"),
            "validation": state.get("validation_result"),
        }

        try:
            task = await self.writer_a2a.send_message(
                text=state.get("analysis", ""),
                data=payload_data,
            )
            report_text = ""
            for art in task.get("artifacts", []):
                for part in art.get("parts", []):
                    if part.get("kind") == "text":
                        report_text = part.get("text", "")
            audit.append(f"A2A Writer Agent ({task.get('id')}) generated report")
            return {"report": report_text, "audit_trail": audit}
        except Exception as exc:
            errors.append(f"A2A Writer Agent unreachable: {exc}")
            audit.append(f"A2A Writer fallback used: {exc}")
            return {"report": state.get("analysis", ""), "audit_trail": audit, "errors": errors}

    async def finalize_node(self, state: DocumentFlowState) -> dict[str, Any]:
        """Step 6: Persist audit record and assemble final answer."""
        thread_id = state.get("thread_id", "unknown")
        self.store.log_audit(
            thread_id=thread_id,
            stage="finalize",
            status="completed",
            doc_id=state.get("doc_id"),
            details={
                "validation_passed": state.get("validation_passed"),
                "retries": state.get("retry_count", 0),
                "errors": state.get("errors", []),
            },
        )
        final_answer = state.get("report") or state.get("analysis") or ""
        return {"final_answer": final_answer}

    def _build_graph(self):
        builder = StateGraph(DocumentFlowState)
        builder.add_node("intake", self.intake_node)
        builder.add_node("extract_and_rag", self.extraction_rag_node)
        builder.add_node("analyze", self.analysis_node)
        builder.add_node("a2a_validate", self.a2a_validation_node)
        builder.add_node("a2a_write", self.a2a_writer_node)
        builder.add_node("finalize", self.finalize_node)

        builder.add_edge(START, "intake")
        builder.add_edge("intake", "extract_and_rag")
        builder.add_edge("extract_and_rag", "analyze")
        builder.add_edge("analyze", "a2a_validate")
        builder.add_conditional_edges(
            "a2a_validate",
            self.route_after_validation,
            {
                "retry_analysis": "analyze",
                "write_report": "a2a_write",
            },
        )
        builder.add_edge("a2a_write", "finalize")
        builder.add_edge("finalize", END)

        return builder.compile(checkpointer=self.checkpointer)

    async def run(self, initial_state: DocumentFlowState, thread_id: str | None = None) -> DocumentFlowState:
        """Execute the full document-processing graph for a thread_id."""
        resolved_thread = thread_id or initial_state.get("thread_id") or f"thr_{uuid.uuid4().hex[:10]}"
        initial_state["thread_id"] = resolved_thread
        config = {"configurable": {"thread_id": resolved_thread}}
        return await self.graph.ainvoke(initial_state, config=config)

    async def stream(
        self, initial_state: DocumentFlowState, thread_id: str | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream LangGraph node-by-node execution updates."""
        resolved_thread = thread_id or initial_state.get("thread_id") or f"thr_{uuid.uuid4().hex[:10]}"
        initial_state["thread_id"] = resolved_thread
        config = {"configurable": {"thread_id": resolved_thread}}
        async for event in self.graph.astream(initial_state, config=config, stream_mode="updates"):
            yield event

    async def get_state(self, thread_id: str) -> dict[str, Any] | None:
        """Retrieve checkpointed state for a thread_id."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self.graph.aget_state(config)
        if not snapshot or not snapshot.values:
            return None
        return dict(snapshot.values)


orchestrator = DocumentOrchestrator()
