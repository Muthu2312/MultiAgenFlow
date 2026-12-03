"""Remote A2A Report Writer Agent (Port 8003)."""

from __future__ import annotations

import json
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

WRITER_CARD = AgentCard(
    name="Executive Document Report Writer Agent",
    description=(
        "Independently deployed A2A agent that transforms validated document analysis, "
        "retrieved RAG context, and compliance verdicts into polished Markdown reports."
    ),
    url=settings.a2a_writer_url,
    capabilities=AgentCapabilities(streaming=False, stateTransitionHistory=True),
    skills=[
        AgentSkill(
            id="generate_executive_report",
            name="Generate Executive Report",
            description="Produces structured Markdown reports with findings, entities, and compliance status.",
            tags=["writing", "reporting", "summarization"],
            examples=["Generate an executive report from the validated contract analysis."],
        )
    ],
)


def _mock_report(text_input: str, data_input: dict[str, Any]) -> str:
    title = data_input.get("title") or "Document Processing Report"
    doc_type = data_input.get("doc_type", "general")
    analysis = data_input.get("analysis") or text_input
    validation = data_input.get("validation", {})
    entities = data_input.get("extracted_entities", {})

    return (
        f"# {title}\n\n"
        f"**Document Type:** `{doc_type}`  \n"
        f"**Validation Status:** `{'PASSED' if validation.get('passed', True) else 'FAILED'}` "
        f"(Score: {validation.get('score', 'N/A')})\n\n"
        f"## Executive Analysis\n{analysis}\n\n"
        f"## Extracted Entities\n```json\n{json.dumps(entities, indent=2)}\n```\n\n"
        f"## Compliance Notes\n"
        f"- Warnings: {validation.get('warnings', [])}\n"
        f"- Recommendation: {validation.get('recommendation', 'Approved')}\n"
    )


async def handle_writer_task(
    text_input: str, data_input: dict[str, Any]
) -> tuple[str, list[Artifact]]:
    """Generate a structured Markdown report using OpenAI or deterministic template."""
    llm = get_chat_model(temperature=0.3)
    if llm is not None:
        prompt = (
            "You are an expert technical and compliance report writer.\n"
            "Generate a clear, well-structured Markdown report based ONLY on the provided "
            "validated document analysis, extracted entities, and compliance verdict. "
            "Do not invent unsupported facts.\n\n"
            f"Context:\n{json.dumps(data_input, indent=2)[:5000]}\n\n"
            f"Notes:\n{text_input[:2000]}"
        )
        try:
            resp = await llm.ainvoke(
                [
                    SystemMessage(content="Write a concise, accurate Markdown report."),
                    HumanMessage(content=prompt),
                ]
            )
            report_md = str(resp.content).strip()
        except Exception:
            report_md = _mock_report(text_input, data_input)
    else:
        report_md = _mock_report(text_input, data_input)

    artifact = Artifact(
        name="executive_report.md",
        description="Final structured Markdown document processing report.",
        parts=[{"kind": "text", "text": report_md}],
    )
    return "Executive report generated successfully.", [artifact]


app = create_a2a_app(
    agent_card=WRITER_CARD,
    handler=handle_writer_task,
    api_key=settings.a2a_api_key,
)

if __name__ == "__main__":
    uvicorn.run(app, host=settings.a2a_writer_host, port=settings.a2a_writer_port)
