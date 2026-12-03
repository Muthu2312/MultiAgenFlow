const NODE_ORDER = [
  "intake",
  "extract_and_rag",
  "analyze",
  "a2a_validate",
  "a2a_write",
  "finalize",
];

let inputMode = "sample";
let currentThreadId = null;
let accumulatedState = {};
let ecosystemCache = {};

const $ = (id) => document.getElementById(id);

function nowStamp() {
  return new Date().toLocaleTimeString([], { hour12: false });
}

function logEvent(message, level = "info") {
  const log = $("telemetryLog");
  const entry = document.createElement("div");
  entry.className = `log-entry ${level}`;
  entry.textContent = `[${nowStamp()}] ${message}`;
  log.appendChild(entry);
  log.scrollTop = log.scrollHeight;
}

function setStageStatus(node, status, label) {
  const card = document.querySelector(`.stage-card[data-node="${node}"]`);
  const badge = $(`status-${node}`);
  if (!card || !badge) return;
  card.classList.remove("running", "completed", "retrying", "failed");
  badge.classList.remove("running", "completed", "retrying", "failed");
  if (status !== "pending") {
    card.classList.add(status);
    badge.classList.add(status);
  }
  badge.textContent = label || status;
}

function setStageMeta(node, chips) {
  const box = $(`meta-${node}`);
  if (!box) return;
  box.innerHTML = "";
  chips.forEach((text) => {
    const span = document.createElement("span");
    span.className = "meta-chip";
    span.textContent = text;
    box.appendChild(span);
  });
}

function resetPipelineUI() {
  NODE_ORDER.forEach((n) => {
    setStageStatus(n, "pending", "Pending");
    setStageMeta(n, []);
  });
  accumulatedState = {};
  $("reportOutput").textContent = "Streaming pipeline...";
  $("entitiesGrid").textContent = "Waiting for extraction...";
  $("ragChunks").textContent = "Waiting for RAG retrieval...";
  $("validationOutput").textContent = "Waiting for A2A Validator...";
  $("analysisOutput").textContent = "Waiting for Analysis Agent...";
  $("rawStateOutput").textContent = "{}";
}

function renderMarkdownLite(md) {
  if (!md) return "<span class='muted'>No report generated.</span>";
  const escaped = md
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return escaped
    .replace(/^### (.*)$/gm, "<h3>$1</h3>")
    .replace(/^## (.*)$/gm, "<h2>$1</h2>")
    .replace(/^# (.*)$/gm, "<h1>$1</h1>")
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\n/g, "<br/>");
}

function updateInspector() {
  if (accumulatedState.report || accumulatedState.final_answer) {
    $("reportOutput").innerHTML = renderMarkdownLite(
      accumulatedState.report || accumulatedState.final_answer
    );
  }

  if (accumulatedState.extracted_entities) {
    const ent = accumulatedState.extracted_entities;
    const grid = $("entitiesGrid");
    grid.innerHTML = "";
    Object.entries(ent).forEach(([k, v]) => {
      const div = document.createElement("div");
      div.className = "entity-card";
      div.innerHTML = `<strong>${k}</strong>: ${JSON.stringify(v)}`;
      grid.appendChild(div);
    });
  }

  if (accumulatedState.rag_context) {
    const rag = $("ragChunks");
    rag.innerHTML = "";
    if (!accumulatedState.rag_context.length) {
      rag.textContent = "No matching RAG chunks.";
    } else {
      accumulatedState.rag_context.forEach((c) => {
        const div = document.createElement("div");
        div.className = "rag-card";
        div.innerHTML = `<strong>${c.title}</strong> (score: ${c.score})<br/>${c.content}`;
        rag.appendChild(div);
      });
    }
  }

  if (accumulatedState.validation_result) {
    $("validationOutput").textContent = JSON.stringify(accumulatedState.validation_result, null, 2);
  }
  if (accumulatedState.analysis) {
    $("analysisOutput").textContent = accumulatedState.analysis;
  }
  $("rawStateOutput").textContent = JSON.stringify(accumulatedState, null, 2);
}

function handleNodeUpdate(node, stateUpdate) {
  Object.assign(accumulatedState, stateUpdate);
  const nextIndex = NODE_ORDER.indexOf(node) + 1;

  if (node === "intake") {
    setStageStatus("intake", "completed", "Completed");
    setStageMeta("intake", [
      `doc_id: ${stateUpdate.doc_id || "n/a"}`,
      `type: ${stateUpdate.doc_type || "general"}`,
      `words: ${stateUpdate.metrics?.word_count ?? 0}`,
    ]);
    logEvent(`[intake] Classified as '${stateUpdate.doc_type}', ingested ${stateUpdate.doc_id}`, "success");
  } else if (node === "extract_and_rag") {
    setStageStatus("extract_and_rag", "completed", "Completed");
    const ragCount = (stateUpdate.rag_context || []).length;
    const amtCount = (stateUpdate.extracted_entities?.monetary_amounts || []).length;
    setStageMeta("extract_and_rag", [`amounts: ${amtCount}`, `rag_chunks: ${ragCount}`]);
    logEvent(`[extract_and_rag] Extracted entities & retrieved ${ragCount} RAG chunks via MCP`, "success");
  } else if (node === "analyze") {
    setStageStatus("analyze", "completed", "Completed");
    setStageMeta("analyze", [`chars: ${(stateUpdate.analysis || "").length}`]);
    logEvent(`[analyze] Generated document analysis`, "success");
  } else if (node === "a2a_validate") {
    const passed = stateUpdate.validation_passed !== false;
    const score = stateUpdate.validation_result?.score ?? "n/a";
    if (passed) {
      setStageStatus("a2a_validate", "completed", `Passed (${score})`);
      logEvent(`[a2a_validate] Remote A2A Validator PASSED (score=${score})`, "success");
    } else {
      setStageStatus("a2a_validate", "retrying", `Retrying (${stateUpdate.retry_count})`);
      logEvent(`[a2a_validate] Validation failed -> looping back to analyze`, "warn");
      setStageStatus("analyze", "running", "Re-analyzing");
    }
    setStageMeta("a2a_validate", [
      `passed: ${passed}`,
      `score: ${score}`,
      `warnings: ${(stateUpdate.validation_result?.warnings || []).length}`,
    ]);
  } else if (node === "a2a_write") {
    setStageStatus("a2a_write", "completed", "Completed");
    setStageMeta("a2a_write", [`report_chars: ${(stateUpdate.report || "").length}`]);
    logEvent(`[a2a_write] Remote A2A Writer produced executive_report.md`, "success");
  } else if (node === "finalize") {
    setStageStatus("finalize", "completed", "Completed");
    setStageMeta("finalize", [`thread: ${accumulatedState.thread_id || currentThreadId}`]);
    logEvent(`[finalize] Persisted checkpoint & audit trail`, "success");
  }

  if (nextIndex > 0 && nextIndex < NODE_ORDER.length && node !== "a2a_validate") {
    const nextNode = NODE_ORDER[nextIndex];
    if ($(`status-${nextNode}`)?.textContent === "Pending") {
      setStageStatus(nextNode, "running", "Running...");
    }
  }
  if (node === "a2a_validate" && stateUpdate.validation_passed !== false) {
    setStageStatus("a2a_write", "running", "Running...");
  }

  updateInspector();
}

async function refreshEcosystem() {
  try {
    const [healthRes, agentsRes] = await Promise.all([fetch("/health"), fetch("/agents")]);
    const health = await healthRes.json();
    const agents = await agentsRes.json();
    ecosystemCache = agents;

    $("svcOrchestrator").className = "svc-pill online";
    $("llmBadge").textContent = `LLM: ${health.llm_mode}`;

    const mcpOnline = Array.isArray(agents.mcp_tools) && agents.mcp_tools.length > 0;
    $("svcMcp").className = `svc-pill clickable ${mcpOnline ? "online" : "offline"}`;

    const valOnline = agents.a2a_agents?.validator && !agents.a2a_agents.validator.error;
    $("svcValidator").className = `svc-pill clickable ${valOnline ? "online" : "offline"}`;

    const wrtOnline = agents.a2a_agents?.writer && !agents.a2a_agents.writer.error;
    $("svcWriter").className = `svc-pill clickable ${wrtOnline ? "online" : "offline"}`;
  } catch (err) {
    $("svcOrchestrator").className = "svc-pill offline";
    logEvent(`Health check failed: ${err.message}`, "error");
  }
}

async function refreshDocs() {
  try {
    const res = await fetch("/documents?limit=15");
    const data = await res.json();
    const list = $("kbList");
    list.innerHTML = "";
    if (!data.documents?.length) {
      list.innerHTML = "<li class='muted'>No documents ingested yet.</li>";
      return;
    }
    data.documents.forEach((d) => {
      const li = document.createElement("li");
      li.textContent = `${d.title} [${d.doc_type}] (${d.doc_id})`;
      list.appendChild(li);
    });
  } catch {
    $("kbList").innerHTML = "<li class='muted'>Failed to load documents.</li>";
  }
}

async function runPipeline() {
  const btn = $("runBtn");
  btn.disabled = true;
  resetPipelineUI();

  try {
    let payload = {
      question: $("questionInput").value.trim(),
      max_retries: Number($("maxRetries").value),
      thread_id: $("threadIdInput").value.trim() || null,
    };

    if (inputMode === "sample") {
      const sample = $("sampleSelect").value;
      payload.file_path = sample;
      payload.document_title = sample;
    } else if (inputMode === "inline") {
      payload.document_title = $("docTitle").value.trim() || "Inline Document";
      payload.document_text = $("docText").value;
    } else if (inputMode === "upload") {
      const file = $("fileInput").files[0];
      if (!file) throw new Error("Please select a file to upload.");
      const form = new FormData();
      form.append("file", file);
      logEvent(`Uploading ${file.name}...`, "info");
      const upRes = await fetch("/upload", { method: "POST", body: form });
      if (!upRes.ok) throw new Error("File upload failed.");
      const upData = await upRes.json();
      payload.file_path = upData.file_path;
      payload.document_title = upData.document_title;
    }

    setStageStatus("intake", "running", "Running...");
    logEvent("Starting LangGraph SSE stream (/process/stream)...", "info");

    const resp = await fetch("/process/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status} from /process/stream`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const line = frame.trim();
        if (!line.startsWith("data:")) continue;
        const evt = JSON.parse(line.slice(5).trim());
        if (evt.event === "started") {
          currentThreadId = evt.thread_id;
          $("activeThreadPill").textContent = `thread: ${currentThreadId}`;
          $("loadCheckpointBtn").disabled = false;
          logEvent(`Graph started (thread_id=${currentThreadId})`, "info");
        } else if (evt.event === "node_update") {
          handleNodeUpdate(evt.node, evt.state);
        } else if (evt.event === "done") {
          logEvent("Pipeline execution complete!", "success");
          await refreshDocs();
        } else if (evt.event === "error") {
          logEvent(`Pipeline error: ${evt.error}`, "error");
        }
      }
    }
  } catch (err) {
    logEvent(`Error: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
  }
}

function openModal(title, data) {
  $("modalTitle").textContent = title;
  $("modalBody").textContent = JSON.stringify(data, null, 2);
  $("modalOverlay").classList.remove("hidden");
}

// Event bindings
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".mode-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    inputMode = btn.dataset.mode;
    const target = inputMode === "sample" ? "modeSample" : inputMode === "inline" ? "modeInline" : "modeUpload";
    $(target).classList.add("active");
  });
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

$("runBtn").addEventListener("click", runPipeline);
$("refreshHealthBtn").addEventListener("click", refreshEcosystem);
$("refreshDocsBtn").addEventListener("click", refreshDocs);
$("clearLogBtn").addEventListener("click", () => {
  $("telemetryLog").innerHTML = "";
});

$("loadCheckpointBtn").addEventListener("click", async () => {
  if (!currentThreadId) return;
  const res = await fetch(`/runs/${currentThreadId}`);
  const data = await res.json();
  openModal(`LangGraph Checkpoint (${currentThreadId})`, data);
});

$("copyReportBtn").addEventListener("click", async () => {
  const text = accumulatedState.report || accumulatedState.final_answer || "";
  if (text) await navigator.clipboard.writeText(text);
});

$("svcMcp").addEventListener("click", () =>
  openModal("MCP Document Tools Server (:8002)", {
    mcp_url: ecosystemCache.mcp_url,
    discovered_tools: ecosystemCache.mcp_tools || [],
  })
);
$("svcValidator").addEventListener("click", () =>
  openModal("A2A Validation Agent Card (:8001)", ecosystemCache.a2a_agents?.validator || {})
);
$("svcWriter").addEventListener("click", () =>
  openModal("A2A Report Writer Agent Card (:8003)", ecosystemCache.a2a_agents?.writer || {})
);
$("closeModalBtn").addEventListener("click", () => $("modalOverlay").classList.add("hidden"));

refreshEcosystem();
refreshDocs();
