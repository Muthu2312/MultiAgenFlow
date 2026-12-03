"""Production-style A2A JSON-RPC 2.0 client with Agent Card discovery and auth."""

from __future__ import annotations

import uuid
from typing import Any

import httpx

from src.config import get_settings


class A2AClient:
    """Client for discovering and invoking remote A2A-compliant agents."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 120.0) -> None:
        settings = get_settings()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else settings.a2a_api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def get_agent_card(self) -> dict[str, Any]:
        """Fetch the remote agent's capability card."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(f"{self.base_url}/.well-known/agent-card.json", headers=self._headers())
            if resp.status_code == 404:
                resp = await client.get(f"{self.base_url}/.well-known/agent.json", headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    async def send_message(
        self,
        text: str,
        data: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Send a task via A2A JSON-RPC `message/send` and return the completed Task payload."""
        parts: list[dict[str, Any]] = [{"kind": "text", "text": text}]
        if data is not None:
            parts.append({"kind": "data", "data": data})

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "message/send",
            "params": {
                "message": {
                    "messageId": str(uuid.uuid4()),
                    "role": "user",
                    "parts": parts,
                }
            },
        }
        if task_id:
            payload["params"]["taskId"] = task_id

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/",
                json=payload,
                headers=self._headers(),
            )
            resp.raise_for_status()
            body = resp.json()

        if "error" in body and body["error"]:
            raise RuntimeError(f"A2A error from {self.base_url}: {body['error']}")
        return body["result"]

    async def get_task(self, task_id: str) -> dict[str, Any]:
        """Query task status/artifacts via A2A JSON-RPC `tasks/get`."""
        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/get",
            "params": {"id": task_id},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/",
                json=payload,
                headers=self._headers(),
            )
            resp.raise_for_status()
            body = resp.json()
        if "error" in body and body["error"]:
            raise RuntimeError(f"A2A tasks/get error: {body['error']}")
        return body["result"]
