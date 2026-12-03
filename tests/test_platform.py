"""Unit and integration tests for MCP tools, A2A agents, and LangGraph orchestrator."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["LLM_MODE"] = "mock"

from a2a_agents.protocol import AgentCard, AgentSkill, Artifact, create_a2a_app
from a2a_agents.validation_agent import app as validator_app
from a2a_agents.writer_agent import app as writer_app
from mcp_server.server import (
    calculate,
    extract_structured_entities,
    ingest_document,
    parse_local_file,
)
from orchestrator.graph import DocumentOrchestrator
from src.storage.doc_store import DocumentStore


def test_document_store_ingest_and_search(tmp_path: Path) -> None:
    store = DocumentStore(db_path=tmp_path / "test.db")
    res = store.ingest_document(
        title="Test Invoice",
        content="Invoice total amount due is $13,770.00 for cloud OCR services.",
        doc_type="invoice",
    )
    assert res["doc_id"].startswith("doc_")
    assert res["chunk_count"] >= 1

    matches = store.search_chunks("cloud OCR invoice", top_k=2)
    assert len(matches) == 1
    assert matches[0]["doc_id"] == res["doc_id"]


def test_mcp_tools_entities_calculate_and_sandbox() -> None:
    entities = json.loads(
        extract_structured_entities(
            "Contact billing@acme.com on 2026-11-15 for $12,750.00 plus 8% tax."
        )
    )
    assert "billing@acme.com" in entities["emails"]
    assert "$12,750.00" in entities["monetary_amounts"]
    assert "8%" in entities["percentages"]
    assert "2026-11-15" in entities["dates"]

    calc_ok = json.loads(calculate("12750 * 1.08"))
    assert calc_ok["result"] == pytest.approx(13770.0)

    calc_bad = json.loads(calculate("__import__('os').system('echo nope')"))
    assert "error" in calc_bad

    traversal = json.loads(parse_local_file("../../etc/passwd"))
    assert "error" in traversal


def test_a2a_validator_and_writer_endpoints() -> None:
    val_client = TestClient(validator_app)
    card = val_client.get("/.well-known/agent-card.json")
    assert card.status_code == 200
    assert card.json()["name"] == "Document Compliance & Validation Agent"

    rpc_resp = val_client.post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": "1",
            "method": "message/send",
            "params": {
                "message": {
                    "messageId": "m1",
                    "role": "user",
                    "parts": [
                        {
                            "kind": "text",
                            "text": "Invoice #INV-2026-0412 analyzed with subtotal $12,750.00 and total $13,770.00.",
                        },
                        {
                            "kind": "data",
                            "data": {
                                "doc_type": "invoice",
                                "extracted_entities": {"monetary_amounts": ["$13,770.00"]},
                            },
                        },
                    ],
                }
            },
        },
    )
    assert rpc_resp.status_code == 200
    task = rpc_resp.json()["result"]
    assert task["status"]["state"] == "completed"
    task_id = task["id"]

    get_resp = val_client.post(
        "/",
        json={"jsonrpc": "2.0", "id": "2", "method": "tasks/get", "params": {"id": task_id}},
    )
    assert get_resp.status_code == 200
    assert get_resp.json()["result"]["id"] == task_id

    writer_client = TestClient(writer_app)
    writer_resp = writer_client.post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": "3",
            "method": "message/send",
            "params": {
                "message": {
                    "messageId": "m2",
                    "role": "user",
                    "parts": [
                        {"kind": "text", "text": "Summary analysis"},
                        {"kind": "data", "data": {"title": "Invoice Report", "doc_type": "invoice"}},
                    ],
                }
            },
        },
    )
    assert writer_resp.status_code == 200
    assert writer_resp.json()["result"]["status"]["state"] == "completed"
    assert "# Invoice Report" in writer_resp.json()["result"]["artifacts"][0]["parts"][0]["text"]


def test_a2a_bearer_auth_protection() -> None:
    async def dummy_handler(text: str, data: dict):
        return "ok", [Artifact(name="out.txt", parts=[{"kind": "text", "text": "ok"}])]

    secured_app = create_a2a_app(
        agent_card=AgentCard(
            name="Secured Agent",
            description="Test",
            url="http://localhost:9999",
            skills=[AgentSkill(id="s1", name="S1", description="Test skill")],
        ),
        handler=dummy_handler,
        api_key="secret-token",
    )
    client = TestClient(secured_app)
    unauth = client.post("/", json={"jsonrpc": "2.0", "id": "1", "method": "tasks/get", "params": {"id": "x"}})
    assert unauth.status_code == 401


@pytest.mark.asyncio
async def test_langgraph_orchestrator_end_to_end(tmp_path: Path) -> None:
    orch = DocumentOrchestrator()
    orch.store = DocumentStore(db_path=tmp_path / "orch.db")

    # Wire A2A clients to in-process ASGI TestClients? Use direct mock on A2AClient.send_message
    async def mock_validate(text: str, data: dict):
        return {
            "id": "task_val_1",
            "artifacts": [
                {
                    "parts": [
                        {
                            "kind": "data",
                            "data": {"passed": True, "score": 0.95, "issues": [], "warnings": []},
                        }
                    ]
                }
            ],
        }

    async def mock_write(text: str, data: dict):
        return {
            "id": "task_wrt_1",
            "artifacts": [
                {
                    "parts": [
                        {"kind": "text", "text": f"# Report: {data.get('title')}\n\nValidated."}
                    ]
                }
            ],
        }

    orch.validator_a2a.send_message = mock_validate  # type: ignore[method-assign]
    orch.writer_a2a.send_message = mock_write  # type: ignore[method-assign]

    result = await orch.run(
        {
            "question": "Summarize invoice totals and compliance requirements.",
            "document_title": "Sample Invoice",
            "document_text": "Invoice #101 Bill To: test@example.com Total Amount Due: $13,770.00 Date: 2026-11-15",
            "max_retries": 1,
        },
        thread_id="test_thread_1",
    )

    assert result["doc_type"] == "invoice"
    assert result["validation_passed"] is True
    assert "# Report: Sample Invoice" in result["final_answer"]

    saved_state = await orch.get_state("test_thread_1")
    assert saved_state is not None
    assert saved_state["thread_id"] == "test_thread_1"


def test_frontend_ui_and_sse_stream() -> None:
    from main import app as gateway_app

    client = TestClient(gateway_app)
    home = client.get("/")
    assert home.status_code == 200
    assert "MultiAgentFlow" in home.text

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "handleNodeUpdate" in js.text

    stream_resp = client.post(
        "/process/stream",
        json={
            "document_title": "Stream Test",
            "document_text": "Invoice #99 Total Amount Due: $500.00 Date: 2026-12-01",
            "question": "Summarize invoice.",
        },
    )
    assert stream_resp.status_code == 200
    body = stream_resp.text
    assert '"event": "started"' in body
    assert '"node": "intake"' in body
    assert '"node": "finalize"' in body
    assert '"event": "done"' in body

