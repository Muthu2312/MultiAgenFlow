# MultiAgentFlow — LangGraph + A2A + MCP Document Processing Platform

A complete, modular multi-agent document processing platform demonstrating how **LangGraph**, **MCP (Model Context Protocol)**, **A2A (Agent-to-Agent Protocol)**, **local LangChain tools**, and **OpenAI** work together in production-style architecture.

---

## 1. Architecture & Protocol Separation

| Technology | Role in This Platform | Port / Module |
|---|---|---|
| **LangGraph** | Stateful workflow orchestration (`StateGraph`, conditional retry routing, checkpointing, SSE streaming) | `8000` (`orchestrator/graph.py`, `main.py`) |
| **MCP** | Connects agents to tools, local files, SQLite/RAG knowledge base, resources, and prompts | `8002` (`mcp_server/server.py`) |
| **A2A** | Standardized JSON-RPC 2.0 + Agent Card communication with independently deployed remote agents | `8001` (`a2a_agents/validation_agent.py`), `8003` (`a2a_agents/writer_agent.py`) |
| **Local Tools** | Fast in-process LangChain `@tool` helpers (`classify_document_type`, `summarize_metrics`) | `orchestrator/tools.py` |
| **OpenAI (`ChatOpenAI`)** | LLM reasoning, ReAct tool calling, validation, and report generation (with `LLM_MODE=mock` fallback) | `src/llm_factory.py` |

### Workflow Pipeline
1. **Intake (`intake`)**: Loads inline text or parses a local file via MCP `parse_local_file`, classifies `doc_type` with a local tool, computes metrics, and ingests into the SQLite RAG store via MCP `ingest_document`.
2. **Extraction & RAG (`extract_and_rag`)**: Extracts dates, emails, amounts, and percentages via MCP `extract_structured_entities` and retrieves policy/context chunks via MCP `search_knowledge`.
3. **Analysis (`analyze`)**: Uses OpenAI (`create_react_agent` with MCP + local tools) or deterministic fallback to synthesize findings.
4. **Remote Validation (`a2a_validate`)**: Calls the **A2A Validation Agent (Port 8001)** via JSON-RPC `message/send`. If validation fails and retries remain, LangGraph routes back to `analyze` with feedback.
5. **Remote Report Writing (`a2a_write`)**: Calls the **A2A Writer Agent (Port 8003)** via JSON-RPC `message/send` to produce the final Markdown report artifact.
6. **Finalize (`finalize`)**: Persists the audit trail and returns the final answer & checkpointed state.

---

## 2. Quick Start (Local)

### 1) Create virtual environment & install dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Configure environment
Copy `.env.example` to `.env`:
```bash
copy .env.example .env
```
- Set `OPENAI_API_KEY` to use OpenAI (`gpt-4.1-mini` by default).
- Leave `LLM_MODE=auto` (automatically uses OpenAI when a key is set, or `mock` mode for zero-key local testing).
- Optionally set `A2A_API_KEY` to enable Bearer token authentication on A2A endpoints, and `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` for LangSmith observability.

### 3) Run all 4 services
**Option A — Single command runner:**
```bash
python scripts/run_all.py
```

**Option B — 4 separate terminals (recommended for seeing per-service logs):**
```bash
python -m mcp_server.server          # Port 8002: MCP Server
python -m a2a_agents.validation_agent # Port 8001: A2A Validation Agent
python -m a2a_agents.writer_agent     # Port 8003: A2A Report Writer Agent
python main.py                        # Port 8000: FastAPI + LangGraph Orchestrator
```

### 4) Test via Swagger UI or `curl`
Open **http://127.0.0.1:8000/docs**

- `GET /health` — Service & MCP tool status
- `GET /agents` — Discovers remote A2A Agent Cards (`/.well-known/agent-card.json`) and MCP tools
- `POST /process` — Process inline text or a file in `data/documents/` (e.g. `sample_invoice.txt` or `sample_contract.md`)
- `POST /process/upload` — Upload a `.txt`, `.md`, `.json`, `.csv`, or `.pdf` file and process it
- `POST /process/stream` — Stream intermediate LangGraph node updates over SSE
- `GET /runs/{thread_id}` — Inspect persisted LangGraph checkpoint state
- `GET /documents` — List ingested documents in the knowledge base

Example `POST /process` body:
```json
{
  "document_title": "Sample Invoice",
  "file_path": "sample_invoice.txt",
  "question": "Extract all monetary amounts, check compliance thresholds, and generate an executive report."
}
```

---

## 3. Run with Docker Compose
```bash
docker compose up --build
```

---

## 4. Run Automated Tests
```bash
pytest -v
```
