"""Remote A2A Document Validation Agent (Port 8001)."""

from __future__ import annotations

import json
import re
from typing import Any

import uvicorn
from langchain_core.messages import HumanMessage, SystemMessage

from a2a_agents.protocol import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    Artifact,
    create_a2a_app,
)
from src.config import get_settings
from src.llm_factory import get_chat_model

settings = get_settings()

VALIDATOR_CARD = AgentCard(
    name="Document Compliance & Validation Agent",
    description=(
        "Independently deployed A2A agent that validates extracted document data, "
        "checks compliance rules, verifies numerical/factual consistency, and returns "
        "a structured validation verdict."
    ),
    url=settings.a2a_validator_url,
    capabilities=AgentCapabilities(streaming=False, stateTransitionHistory=True),
    skills=[
        AgentSkill(
            id="validate_document_compliance",
            name="Validate Document Compliance",
            description="Checks completeness, entities, monetary thresholds, and policy compliance.",
            tags=["validation", "compliance", "audit", "documents"],
            examples=["Validate extracted invoice analysis against compliance policy."],
        ),
        AgentSkill(
            id="check_factual_consistency",
            name="Check Factual Consistency",
            description="Verifies that analysis claims match extracted source entities.",
            tags=["fact-check", "consistency"],
        ),
    ],
)


def _deterministic_validate(text_input: str, data_input: dict[str, Any]) -> dict[str, Any]:
    """Rule-based validation used in mock mode or as a structural baseline."""
    analysis = data_input.get("analysis", "") or text_input
    extracted = data_input.get("extracted_entities", {})
    doc_type = data_input.get("doc_type", "general")

    issues: list[str] = []
    warnings: list[str] = []

    if len(analysis.strip()) < 40:
        issues.append("Analysis is too brief (< 40 chars) to satisfy document review standards.")

    amounts = extracted.get("monetary_amounts", [])
    for amt in amounts:
        numeric = float(re.sub(r"[^\d.]", "", amt) or 0)
        if numeric > 10000:
            warnings.append(
                f"High-value amount detected ({amt} > $10,000): secondary compliance sign-off recommended."
            )

    if doc_type in {"invoice", "contract"} and not (extracted.get("dates") or amounts):
        warnings.append("Financial/legal document has no detected dates or monetary amounts.")

    passed = len(issues) == 0
    score = 0.95 if passed and not warnings else (0.82 if passed else 0.45)
    return {
        "passed": passed,
        "score": score,
        "doc_type": doc_type,
        "issues": issues,
        "warnings": warnings,
        "recommendation": "Approve for report generation." if passed else "Re-extract and enrich analysis.",
    }


async def handle_validation_task(
    text_input: str, data_input: dict[str, Any]
) -> tuple[str, list[Artifact]]:
    """Execute document validation using OpenAI when configured, with deterministic fallback."""
    baseline = _deterministic_validate(text_input, data_input)
    llm = get_chat_model(temperature=0.0)

    if llm is not None and baseline["passed"]:
        prompt = (
            "You are a strict Document Compliance Validation Agent.\n"
            "Review the following document analysis and extracted entities. "
            "Return ONLY valid JSON with keys: passed (bool), score (float 0-1), "
            "issues (list[str]), warnings (list[str]), recommendation (str).\n\n"
            f"Baseline checks: {json.dumps(baseline)}\n"
            f"Input:\n{text_input[:4000]}"
        )
        try:
            resp = await llm.ainvoke(
                [
                    SystemMessage(content="Output strict JSON only."),
                    HumanMessage(content=prompt),
                ]
            )
            raw = str(resp.content).strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                baseline.update({k: v for k, v in parsed.items() if k in baseline})
        except Exception:
            pass

    summary = (
        f"Validation {'PASSED' if baseline['passed'] else 'FAILED'} "
        f"(score={baseline['score']}). {baseline['recommendation']}"
    )
    artifact = Artifact(
        name="validation_result.json",
        description="Structured compliance and consistency validation verdict.",
        parts=[{"kind": "data", "data": baseline}],
    )
    return summary, [artifact]


app = create_a2a_app(
    agent_card=VALIDATOR_CARD,
    handler=handle_validation_task,
    api_key=settings.a2a_api_key,
)

if __name__ == "__main__":
    uvicorn.run(app, host=settings.a2a_validator_host, port=settings.a2a_validator_port)
