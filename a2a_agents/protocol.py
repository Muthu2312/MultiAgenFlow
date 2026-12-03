"""A2A (Agent-to-Agent) Protocol models, task store, and FastAPI server builder."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentSkill(BaseModel):
    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)


class AgentCapabilities(BaseModel):
    streaming: bool = False
    pushNotifications: bool = False
    stateTransitionHistory: bool = True


class AgentCard(BaseModel):
    name: str
    description: str
    url: str
    version: str = "1.0.0"
    protocolVersion: str = "0.2.5"
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    defaultInputModes: list[str] = Field(default_factory=lambda: ["text/plain", "application/json"])
    defaultOutputModes: list[str] = Field(default_factory=lambda: ["text/plain", "application/json"])
    skills: list[AgentSkill] = Field(default_factory=list)


class TextPart(BaseModel):
    kind: Literal["text"] = "text"
    text: str


class DataPart(BaseModel):
    kind: Literal["data"] = "data"
    data: dict[str, Any]


Part = TextPart | DataPart


class A2AMessage(BaseModel):
    messageId: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: Literal["user", "agent"] = "user"
    parts: list[dict[str, Any]]


class Artifact(BaseModel):
    artifactId: str = Field(default_factory=lambda: f"art_{uuid.uuid4().hex[:10]}")
    name: str
    description: str = ""
    parts: list[dict[str, Any]]


class TaskStatus(BaseModel):
    state: Literal["submitted", "working", "completed", "failed", "canceled"]
    timestamp: str = Field(default_factory=_utc_now)
    message: A2AMessage | None = None


class A2ATask(BaseModel):
    id: str = Field(default_factory=lambda: f"task_{uuid.uuid4().hex[:12]}")
    contextId: str = Field(default_factory=lambda: f"ctx_{uuid.uuid4().hex[:10]}")
    status: TaskStatus
    artifacts: list[Artifact] = Field(default_factory=list)
    history: list[A2AMessage] = Field(default_factory=list)


TaskHandler = Callable[[str, dict[str, Any]], Awaitable[tuple[str, list[Artifact]]]]


def extract_text_from_parts(parts: list[dict[str, Any]]) -> str:
    texts: list[str] = []
    for part in parts:
        if part.get("kind") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif part.get("kind") == "data" and isinstance(part.get("data"), dict):
            import json
            texts.append(json.dumps(part["data"], indent=2))
    return "\n".join(texts).strip()


def extract_data_from_parts(parts: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for part in parts:
        if part.get("kind") == "data" and isinstance(part.get("data"), dict):
            merged.update(part["data"])
    return merged


def create_a2a_app(
    agent_card: AgentCard,
    handler: TaskHandler,
    api_key: str = "",
) -> FastAPI:
    """Create a FastAPI app implementing A2A Agent Card discovery and JSON-RPC 2.0 endpoints."""
    app = FastAPI(title=agent_card.name, version=agent_card.version)
    tasks: dict[str, A2ATask] = {}

    def _verify_auth(authorization: str | None) -> None:
        if not api_key:
            return
        expected = f"Bearer {api_key}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing A2A Bearer token")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "healthy", "agent": agent_card.name}

    @app.get("/.well-known/agent.json")
    @app.get("/.well-known/agent-card.json")
    async def get_agent_card() -> dict[str, Any]:
        return agent_card.model_dump()

    @app.post("/")
    async def handle_jsonrpc(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        _verify_auth(authorization)
        body = await request.json()
        rpc_id = body.get("id")
        method = body.get("method")
        params = body.get("params") or {}

        if method == "tasks/get":
            task_id = params.get("id")
            task = tasks.get(task_id)
            if not task:
                return JSONResponse(
                    status_code=404,
                    content={
                        "jsonrpc": "2.0",
                        "id": rpc_id,
                        "error": {"code": -32001, "message": f"Task '{task_id}' not found"},
                    },
                )
            return JSONResponse(content={"jsonrpc": "2.0", "id": rpc_id, "result": task.model_dump()})

        if method != "message/send":
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {"code": -32601, "message": f"Unsupported A2A method: {method}"},
                },
            )

        raw_msg = params.get("message") or {}
        incoming_msg = A2AMessage(**raw_msg)
        task_id = params.get("taskId") or f"task_{uuid.uuid4().hex[:12]}"
        context_id = params.get("contextId") or f"ctx_{uuid.uuid4().hex[:10]}"

        task = A2ATask(
            id=task_id,
            contextId=context_id,
            status=TaskStatus(state="working"),
            history=[incoming_msg],
        )
        tasks[task_id] = task

        try:
            text_input = extract_text_from_parts(incoming_msg.parts)
            data_input = extract_data_from_parts(incoming_msg.parts)
            summary_text, artifacts = await handler(text_input, data_input)

            reply_msg = A2AMessage(
                role="agent",
                parts=[{"kind": "text", "text": summary_text}],
            )
            task.status = TaskStatus(state="completed", message=reply_msg)
            task.artifacts = artifacts
            task.history.append(reply_msg)
        except Exception as exc:
            err_msg = A2AMessage(role="agent", parts=[{"kind": "text", "text": str(exc)}])
            task.status = TaskStatus(state="failed", message=err_msg)

        return JSONResponse(content={"jsonrpc": "2.0", "id": rpc_id, "result": task.model_dump()})

    return app
