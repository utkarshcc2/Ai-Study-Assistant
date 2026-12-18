const SESSION_ID = (() => {
  const storageKey = "ai_study_assistant_session_id";
  let id = localStorage.getItem(storageKey) || sessionStorage.getItem(storageKey);
  if (!id) {
    id = "sess_" + Math.random().toString(36).slice(2, 10);
  }
  localStorage.setItem(storageKey, id);
  sessionStorage.setItem(storageKey, id);
  return id;
})();

const state = {
  stats: null,
  prompts: [],
  activeTool: "chat",
  sourceFilter: null,
  isOnline: false,
  hasServerKey: false,
  selectedModeDraft: "offline",
  chatHistory: [],
  cards: [],
  cardIndex: 0,
  mastery: {},
  quizQuestions: [],
  quizAnswers: {},
  summaryMarkdown: "",
  preview: null,
};

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatSimpleMarkdown(md, sources = []) {
  const escaped = escapeHtml(md);
  const lines = escaped.split(/\r?\n/);
  const htmlParts = [];
  let listTag = null;

  const closeList = () => {
    if (listTag) {
      htmlParts.push(`</${listTag}>`);
      listTag = null;
    }
  };

  const formatInline = (text) =>
    text
      .replace(/\s*`?\[(?:[^\]]*?\s+)?p\.\d+\]`?/g, "")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      closeList();
      continue;
    }
    const formatted = formatInline(line);
    if (line.startsWith("#### ")) {
      closeList();
      htmlParts.push(`<h4>${formatInline(line.slice(5))}</h4>`);
    } else if (line.startsWith("### ")) {
      closeList();
      htmlParts.push(`<h3>${formatInline(line.slice(4))}</h3>`);
    } else if (line.startsWith("- ")) {
      if (listTag !== "ul") {
        closeList();
        htmlParts.push("<ul>");
        listTag = "ul";
      }
      htmlParts.push(`<li>${formatInline(line.slice(2))}</li>`);
    } else if (/^\d+\.\s+/.test(line)) {
      if (listTag !== "ol") {
        closeList();
        htmlParts.push("<ol>");
        listTag = "ol";
      }
      htmlParts.push(`<li>${formatInline(line.replace(/^\d+\.\s+/, ""))}</li>`);
    } else {
      closeList();
      htmlParts.push(`<p>${formatted}</p>`);
    }
  }
  closeList();
  return htmlParts.join("");
}

function wireInlineCitations(container) {
  container.querySelectorAll(".inline-cite-btn").forEach((btn) => {
    btn.onclick = () => {
      const doc = btn.dataset.doc;
      const page = Number(btn.dataset.page || "1");
      if (doc) openPreview(doc, page);
    };
  });
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 3200);
}

async function apiFetch(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("X-Session-Id", SESSION_ID);
  const res = await fetch(path, { ...options, headers });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err.detail) detail = err.detail;
    } catch {
      /* ignore parse error */
    }
    throw new Error(detail);
  }
  return res;
}

function markWorkspaceSaved(isSaved) {
  const chip = document.getElementById("ws-saved-chip");
  if (chip) chip.classList.toggle("hidden", !isSaved);
}

async function syncWorkspacePatch(patch) {
  if (!state.stats) return;
  try {
    await apiFetch("/api/workspace/state", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    markWorkspaceSaved(true);
  } catch {
    /* best-effort persistence sync */
  }
}

function showView(viewName, toolName = null) {
  const landing = document.getElementById("landing-view");
  const workspace = document.getElementById("workspace-view");
  const homeNavBtn = document.querySelector('[data-nav="home"]');
  document.getElementById("tools-dropdown").classList.remove("open");

  if (viewName === "workspace") {
    landing.classList.remove("active");
    workspace.classList.add("active");
    homeNavBtn.classList.remove("active");
    if (toolName) setActiveTool(toolName);
    if (window.location.hash !== "#workspace") {
      window.history.replaceState(null, "", "#workspace");
    }
  } else {
    workspace.classList.remove("active");
    landing.classList.add("active");
    homeNavBtn.classList.add("active");
    if (window.location.hash) {
      window.history.replaceState(null, "", window.location.pathname + window.location.search);
    }
  }
}

function updateLandingCtas() {
  const heroBtn = document.getElementById("hero-start-btn");
  const navBtn = document.getElementById("nav-launch-btn");
  if (state.stats) {
    const n = state.stats.total_documents;
    if (heroBtn) {
      heroBtn.innerHTML = `Resume Saved Workspace (${n} saved) <span>→</span>`;
    }
    if (navBtn) {
      navBtn.innerHTML = `Resume Workspace <span>→</span>`;
    }
  } else {
    if (heroBtn) heroBtn.innerHTML = `Start Studying Free <span>→</span>`;
    if (navBtn) navBtn.innerHTML = `Open Workspace <span>→</span>`;
  }
}

function setActiveTool(tool) {
  state.activeTool = tool;
  document.querySelectorAll(".tool-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tool === tool);
  });
  document.querySelectorAll(".tool-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tool}`);
  });
}

function updateModeUi(status) {
  state.isOnline = Boolean(status.is_online);
  state.hasServerKey = Boolean(status.has_server_key);
  const navBadge = document.getElementById("nav-mode-badge");
  const sidePill = document.getElementById("side-mode-pill");
  const prefix = state.isOnline ? "🟢 " : "⚡ ";
  navBadge.textContent = `${prefix}${status.mode_label} ▾`;
  navBadge.classList.toggle("online", state.isOnline);
  sidePill.textContent = `${prefix}${status.mode_label} ▾`;
  sidePill.classList.toggle("online", state.isOnline);
}

function openModeModal() {
  state.selectedModeDraft = state.isOnline ? "online" : "offline";
  syncModeModalUi();
  document.getElementById("mode-modal").classList.remove("hidden");
}

function closeModeModal() {
  document.getElementById("mode-modal").classList.add("hidden");
}

function syncModeModalUi() {
  const isOnlineDraft = state.selectedModeDraft === "online";
  document.getElementById("choice-offline").classList.toggle("active", !isOnlineDraft);
  document.getElementById("choice-online").classList.toggle("active", isOnlineDraft);
  document.getElementById("online-key-panel").classList.toggle("hidden", !isOnlineDraft);
  document.getElementById("server-key-note").classList.toggle("hidden", !state.hasServerKey);
  const provider = document.getElementById("mode-provider-select").value;
  document.getElementById("mode-apikey-input").classList.toggle("hidden", provider === "ollama");
}

async function applyModeSelection() {
  const mode = state.selectedModeDraft;
  const provider = document.getElementById("mode-provider-select").value;
  const apiKey = document.getElementById("mode-apikey-input").value.trim();
  const btn = document.getElementById("mode-apply-btn");
  btn.disabled = true;
  btn.textContent = "Applying...";
  try {
    const res = await apiFetch("/api/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode,
        provider: mode === "online" ? provider : "",
        api_key: mode === "online" ? apiKey : "",
      }),
    });
    const status = await res.json();
    updateModeUi(status);
    closeModeModal();
    showToast(`Switched to ${status.mode_label} mode!`);
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Apply Mode";
  }
}

function renderQuickChips() {
  const container = document.getElementById("quick-chips");
  if (!container) return;
  container.innerHTML = "";
  const items = state.prompts && state.prompts.length
    ? state.prompts
    : [
        { label: "Quick Summary & Notes", query: "briefly explain" },
        { label: "Key Definitions", query: "List and explain key definitions" },
        { label: "Important Concepts", query: "Explain the important concepts" },
        { label: "Main Takeaways", query: "What are the main exam takeaways?" },
      ];
  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = `✨ ${item.label}`;
    btn.title = item.query;
    btn.onclick = () => sendChatQuestion(item.query);
    container.appendChild(btn);
  }
}

async function selectSourceFilter(sourceName, persist = true) {
  state.sourceFilter = sourceName;
  renderWorkspaceState();
  if (persist) syncWorkspacePatch({ source_filter: sourceName });
  try {
    const q = sourceName ? `?source_filter=${encodeURIComponent(sourceName)}` : "";
    const res = await apiFetch(`/api/prompts${q}`);
    state.prompts = await res.json();
    renderQuickChips();
  } catch {
    /* keep existing prompts if request fails */
  }
}

function renderWorkspaceState() {
  const emptyEl = document.getElementById("ws-empty-state");
  const activeEl = document.getElementById("ws-active-state");
  const docListEl = document.getElementById("sidebar-doc-list");
  const statsChip = document.getElementById("ws-stats-chip");

  if (!state.stats) {
    emptyEl.classList.remove("hidden");
    activeEl.classList.add("hidden");
    docListEl.innerHTML = '<div class="doc-empty">No PDFs indexed yet</div>';
    closePreview();
    return;
  }

  emptyEl.classList.add("hidden");
  activeEl.classList.remove("hidden");
  const docs = state.stats.document_names || [];
  const docCount = state.stats.total_documents;
  const docUnit = docCount === 1 ? "File" : "Files";
  const ocrSuffix = state.stats.ocr_pages > 0 ? ` • 🔍 ${state.stats.ocr_pages} OCR` : "";
  statsChip.textContent = `${docCount} ${docUnit} • ${state.stats.total_pages} Pages${ocrSuffix}`;
  renderQuickChips();

  docListEl.innerHTML = "";

  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = `doc-chip ${state.sourceFilter === null ? "active" : ""}`;
  allBtn.innerHTML = `<span>📚 All Files</span>`;
  allBtn.onclick = () => selectSourceFilter(null);
  docListEl.appendChild(allBtn);

  for (const name of docs) {
    const isImage = /\.(png|jpe?g|webp)$/i.test(name);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `doc-chip ${state.sourceFilter === name ? "active" : ""}`;
    btn.innerHTML = `<span>${isImage ? "🖼️" : "📄"} ${escapeHtml(name)}</span>`;
    btn.onclick = () => selectSourceFilter(name);
    docListEl.appendChild(btn);
  }
}

async function handleLoadDemo(targetTool = "chat") {
  const progress = document.getElementById("upload-progress");
  progress.classList.remove("hidden");
  progress.textContent = "Loading sample study notes...";
  try {
    const res = await apiFetch("/api/demo", { method: "POST" });
    state.stats = await res.json();
    state.prompts = state.stats.suggested_prompts || [];
    state.sourceFilter = null;
    resetStudyOutputs();
    showView("workspace", targetTool);
    renderWorkspaceState();
    updateLandingCtas();
    markWorkspaceSaved(true);
    showToast("Sample study notes ready — ask anything!");
  } catch (err) {
    showToast(err.message);
  } finally {
    progress.classList.add("hidden");
  }
}

async function handleFileUpload(files) {
  if (!files || !files.length) return;
  const progress = document.getElementById("upload-progress");
  progress.classList.remove("hidden");
  progress.textContent = `Indexing ${files.length} file(s)...`;

  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  try {
    const res = await apiFetch("/api/ingest", { method: "POST", body: formData });
    state.stats = await res.json();
    state.prompts = state.stats.suggested_prompts || [];
    state.sourceFilter = null;
    resetStudyOutputs();
    showView("workspace", state.activeTool);
    renderWorkspaceState();
    updateLandingCtas();
    markWorkspaceSaved(true);
    const ocrNote = state.stats.ocr_pages > 0 ? ` (${state.stats.ocr_pages} scanned/image page(s) via OCR)` : "";
    showToast(`Indexed ${state.stats.total_documents} file(s)${ocrNote}!`);
  } catch (err) {
    showToast(err.message);
  } finally {
    progress.classList.add("hidden");
  }
}

function resetStudyOutputs() {
  state.chatHistory = [];
  state.cards = [];
  state.cardIndex = 0;
  state.mastery = {};
  state.quizQuestions = [];
  state.quizAnswers = {};

  const chatBox = document.getElementById("chat-messages");
  chatBox.querySelectorAll(".msg-bubble").forEach((n) => n.remove());
  document.getElementById("chat-welcome").classList.remove("hidden");
  document.getElementById("fc-stage").classList.add("hidden");
  document.getElementById("fc-empty").classList.remove("hidden");
  document.getElementById("sum-output").classList.add("hidden");
  document.getElementById("sum-export-btn").classList.add("hidden");
  document.getElementById("sum-empty").classList.remove("hidden");
  state.summaryMarkdown = "";
  document.getElementById("quiz-list").innerHTML = "";
  document.getElementById("quiz-score-banner").classList.add("hidden");
  document.getElementById("quiz-retake-btn").classList.add("hidden");
  document.getElementById("quiz-empty").classList.remove("hidden");
  closePreview();
}

function shortDocLabel(filename) {
  const stem = filename.replace(/\.(pdf|pptx|png|jpe?g|webp)$/i, "");
  return stem.length > 20 ? `${stem.slice(0, 18).trimEnd()}…` : stem;
}

function buildCitationButtons(sources) {
  const row = document.createElement("div");
  row.className = "cite-strip";
  const snippetsByKey = new Map();
  const orderedEntries = [];
  const distinctDocs = new Set((sources || []).map((item) => item.chunk.source));
  const singleDoc = Boolean(state.sourceFilter) || distinctDocs.size <= 1;
  for (const item of sources || []) {
    const src = item.chunk.source;
    const page = item.chunk.page;
    const key = `${src}::${page}`;
    const snippet = (item.chunk.text || "").trim();
    if (!snippetsByKey.has(key)) {
      snippetsByKey.set(key, snippet ? [snippet] : []);
      orderedEntries.push({ src, page, key });
    } else if (snippet) {
      snippetsByKey.get(key).push(snippet);
    }
  }
  for (const { src, page, key } of orderedEntries) {
    const combinedHighlight = snippetsByKey.get(key).slice(0, 2).join("\n").slice(0, 420);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cite-pill-btn";
    btn.title = `${src} — Page ${page}`;
    btn.textContent = singleDoc ? `👁️ Page ${page}` : `👁️ ${shortDocLabel(src)} • p.${page}`;
    btn.onclick = () => openPreview(src, page, combinedHighlight);
    row.appendChild(btn);
  }
  return row;
}

function buildSingleCiteButton(citation, highlightText = "") {
  const citeMatch = /^\[(.+?)\s+p\.(\d+)\]$/.exec((citation || "").trim());
  if (!citeMatch) return null;
  const [, citeDoc, citePage] = citeMatch;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "cite-pill-btn";
  btn.textContent = `👁️ Page ${citePage}`;
  btn.title = `${citeDoc} — Page ${citePage}`;
  btn.onpointerdown = (e) => e.stopPropagation();
  btn.onclick = (e) => {
    e.stopPropagation();
    openPreview(citeDoc, Number(citePage), highlightText);
  };
  return btn;
}

function createChatTurnDom(question) {
  document.getElementById("chat-welcome").classList.add("hidden");
  const chatBox = document.getElementById("chat-messages");

  const userEl = document.createElement("div");
  userEl.className = "msg-bubble user";
  userEl.textContent = question;
  chatBox.appendChild(userEl);

  const botEl = document.createElement("div");
  botEl.className = "msg-bubble bot";
  botEl.innerHTML = '<div class="msg-answer"><span class="stream-cursor"></span></div>';
  chatBox.appendChild(botEl);
  chatBox.scrollTop = chatBox.scrollHeight;

  return { botEl, answerEl: botEl.querySelector(".msg-answer"), chatBox };
}

function finalizeChatTurnDom(botEl, answerEl, answer, sources, metrics) {
  answerEl.innerHTML = formatSimpleMarkdown(answer, sources);
  wireInlineCitations(botEl);
  if (metrics) {
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = `Answered in ${Number(metrics.total_ms).toFixed(1)} ms`;
    botEl.appendChild(meta);
  }
  if (sources && sources.length) {
    botEl.appendChild(buildCitationButtons(sources));
  }
}

function renderSavedChatHistory(messages) {
  if (!messages || !messages.length) return;
  for (const msg of messages) {
    state.chatHistory.push([msg.question, msg.answer]);
    const { botEl, answerEl, chatBox } = createChatTurnDom(msg.question);
    finalizeChatTurnDom(botEl, answerEl, msg.answer, msg.sources || [], msg.metrics || null);
    chatBox.scrollTop = chatBox.scrollHeight;
  }
}

async function sendChatQuestion(question) {
  const trimmed = question.trim();
  if (!trimmed) return;
  if (!state.stats) {
    showToast("Upload PDFs or load demo notes first.");
    return;
  }

  const { botEl, answerEl, chatBox } = createChatTurnDom(trimmed);
  let sources = [];
  let accumulated = "";
  let finalMetrics = null;

  try {
    const res = await apiFetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: trimmed,
        source_filter: state.sourceFilter,
        chat_history: state.chatHistory.slice(-4),
      }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let sseBuffer = "";

    const handleSseFrame = (frame) => {
      let eventType = "message";
      const dataLines = [];
      for (const line of frame.split(/\r?\n/)) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      const payload = JSON.parse(dataLines.join("\n"));

      if (eventType === "sources") {
        sources = payload.sources || [];
      } else if (eventType === "token") {
        accumulated += payload.text || "";
        answerEl.innerHTML = `${formatSimpleMarkdown(accumulated, sources)}<span class="stream-cursor"></span>`;
        chatBox.scrollTop = chatBox.scrollHeight;
      } else if (eventType === "done") {
        accumulated = payload.answer || accumulated;
        finalMetrics = payload.metrics || null;
      } else if (eventType === "error") {
        throw new Error(payload.detail || "Streaming failed");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuffer += decoder.decode(value, { stream: true });
      const frames = sseBuffer.split("\n\n");
      sseBuffer = frames.pop() || "";
      for (const frame of frames) {
        if (frame.trim()) handleSseFrame(frame);
      }
    }
    if (sseBuffer.trim()) handleSseFrame(sseBuffer);

    state.chatHistory.push([trimmed, accumulated]);
    finalizeChatTurnDom(botEl, answerEl, accumulated, sources, finalMetrics);
    markWorkspaceSaved(true);
  } catch (err) {
    botEl.textContent = `Error: ${err.message}`;
  }
  chatBox.scrollTop = chatBox.scrollHeight;
}

async function openPreview(source, page, highlightText = "") {
  const drawer = document.getElementById("preview-drawer");
  const imgEl = document.getElementById("preview-img");
  const labelEl = document.getElementById("preview-page-label");
  const badgeEl = document.getElementById("preview-highlight-badge");
  document.getElementById("preview-filename").textContent = source;
  badgeEl.classList.add("hidden");
  drawer.classList.remove("hidden");

  try {
    let url = `/api/preview?source=${encodeURIComponent(source)}&page=${page}`;
    if (highlightText && highlightText.trim()) {
      url += `&highlight=${encodeURIComponent(highlightText.trim().slice(0, 420))}`;
    }
    const res = await apiFetch(url);
    const total = Number(res.headers.get("X-Total-Pages") || "1");
    const highlightCount = Number(res.headers.get("X-Highlight-Count") || "0");
    const blob = await res.blob();
    if (state.preview?.objectUrl) URL.revokeObjectURL(state.preview.objectUrl);
    const objectUrl = URL.createObjectURL(blob);
    state.preview = { source, page, total, objectUrl };

    imgEl.src = objectUrl;
    labelEl.textContent = `Page ${page} / ${total}`;
    if (highlightCount > 0) {
      badgeEl.textContent = `✨ ${highlightCount} ${highlightCount === 1 ? "Passage" : "Passages"} Highlighted`;
      badgeEl.classList.remove("hidden");
    }
    document.getElementById("preview-prev-btn").disabled = page <= 1;
    document.getElementById("preview-next-btn").disabled = page >= total;
  } catch (err) {
    showToast(err.message);
  }
}

function closePreview() {
  document.getElementById("preview-drawer").classList.add("hidden");
  if (state.preview?.objectUrl) URL.revokeObjectURL(state.preview.objectUrl);
  state.preview = null;
}

/* Flashcards */
async function buildFlashcards() {
  const topic = document.getElementById("fc-topic-input").value;
  const numCards = Number(document.getElementById("fc-count-select").value);
  const btn = document.getElementById("fc-generate-btn");
  btn.disabled = true;
  btn.textContent = "Building...";
  try {
    const res = await apiFetch("/api/flashcards", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic,
        num_cards: numCards,
        source_filter: state.sourceFilter,
      }),
    });
    const data = await res.json();
    state.cards = data.cards || [];
    state.cardIndex = 0;
    state.mastery = {};
    renderFlashcards();
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Build Deck";
  }
}

function getVisibleCards() {
  const filter = document.getElementById("fc-filter-select").value;
  if (filter === "review") {
    return state.cards.filter((c) => state.mastery[c.card_id] !== "mastered");
  }
  return state.cards;
}

function renderFlashcards() {
  const emptyEl = document.getElementById("fc-empty");
  const stageEl = document.getElementById("fc-stage");
  if (!state.cards.length) {
    emptyEl.classList.remove("hidden");
    stageEl.classList.add("hidden");
    return;
  }
  emptyEl.classList.add("hidden");
  stageEl.classList.remove("hidden");

  const masteredCount = state.cards.filter((c) => state.mastery[c.card_id] === "mastered").length;
  const pct = Math.round((masteredCount / state.cards.length) * 100);
  document.getElementById("fc-mastery-text").textContent = `Mastered ${masteredCount} / ${state.cards.length}`;
  document.getElementById("fc-mastery-fill").style.width = `${pct}%`;

  const visible = getVisibleCards();
  const cardEl = document.getElementById("fc-card");
  cardEl.classList.remove("flipped");
  const flipBtn = document.getElementById("fc-flip-btn");
  if (flipBtn) flipBtn.textContent = "🔄 Show Answer";

  if (!visible.length) {
    document.getElementById("fc-counter").textContent = "COMPLETE";
    document.getElementById("fc-front-text").textContent = "All cards mastered! Switch filter to All Cards or build a new deck.";
    document.getElementById("fc-hint-text").textContent = "🎉 Great revision!";
    document.getElementById("fc-back-text").textContent = "Switch back to All Cards to review anytime.";
    document.getElementById("fc-citation-text").textContent = "";
    return;
  }

  state.cardIndex = Math.min(state.cardIndex, visible.length - 1);
  const card = visible[state.cardIndex];
  const isMastered = state.mastery[card.card_id] === "mastered";

  document.getElementById("fc-counter").textContent = `QUESTION • ${state.cardIndex + 1} OF ${visible.length}`;
  document.getElementById("fc-front-text").textContent = card.front;
  document.getElementById("fc-back-text").textContent = card.back;
  document.getElementById("fc-hint-text").textContent = card.hint ? `💡 ${card.hint}` : "";
  const fcCiteHost = document.getElementById("fc-citation-text");
  fcCiteHost.innerHTML = "";
  const fcCiteBtn = buildSingleCiteButton(card.citation, card.back);
  if (fcCiteBtn) {
    fcCiteHost.appendChild(fcCiteBtn);
  } else {
    fcCiteHost.textContent = card.citation || "";
  }

  for (const tagId of ["fc-status-tag", "fc-status-tag-back"]) {
    const tag = document.getElementById(tagId);
    tag.textContent = isMastered ? "MASTERED" : "STUDYING";
    tag.classList.toggle("mastered", isMastered);
  }
}

function downloadMarkdown(filename, content) {
  const blob = new Blob([content], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function exportFlashcardsMarkdown() {
  if (!state.cards.length) return;
  const lines = ["# AI Study Assistant Flashcards\n"];
  state.cards.forEach((c, idx) => {
    lines.push(`## ${idx + 1}. ${c.front}\n- **Answer:** ${c.back}\n- **Citation:** ${c.citation}\n`);
  });
  downloadMarkdown("ai_study_assistant_flashcards.md", lines.join("\n"));
}

/* Summary */
function renderSummaryOutput(answer, sources, focusTopic = "") {
  if (!answer) return;
  state.summaryMarkdown = answer;
  if (focusTopic) document.getElementById("sum-topic-input").value = focusTopic;
  const out = document.getElementById("sum-output");
  out.innerHTML = formatSimpleMarkdown(answer, sources || []);
  wireInlineCitations(out);
  if (sources?.length) out.appendChild(buildCitationButtons(sources));
  document.getElementById("sum-empty").classList.add("hidden");
  document.getElementById("sum-export-btn").classList.remove("hidden");
  out.classList.remove("hidden");
}

function exportSummaryMarkdown() {
  if (!state.summaryMarkdown) return;
  downloadMarkdown("ai_study_assistant_study_guide.md", state.summaryMarkdown);
}

async function generateSummary() {
  const focus = document.getElementById("sum-topic-input").value;
  const btn = document.getElementById("sum-generate-btn");
  btn.disabled = true;
  btn.textContent = "Generating...";
  try {
    const res = await apiFetch("/api/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ focus_topic: focus, source_filter: state.sourceFilter }),
    });
    const data = await res.json();
    renderSummaryOutput(data.answer, data.sources || []);
    markWorkspaceSaved(true);
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Study Guide";
  }
}

/* Quiz */
async function generateQuiz() {
  const topic = document.getElementById("quiz-topic-input").value;
  const numQ = Number(document.getElementById("quiz-count-select").value);
  const btn = document.getElementById("quiz-generate-btn");
  btn.disabled = true;
  btn.textContent = "Building...";
  try {
    const res = await apiFetch("/api/quiz", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic, num_questions: numQ, source_filter: state.sourceFilter }),
    });
    const data = await res.json();
    state.quizQuestions = data.questions || [];
    state.quizAnswers = {};
    renderQuiz();
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Quiz";
  }
}

function renderQuiz() {
  const listEl = document.getElementById("quiz-list");
  const banner = document.getElementById("quiz-score-banner");
  const emptyEl = document.getElementById("quiz-empty");

  if (!state.quizQuestions.length) {
    emptyEl.classList.remove("hidden");
    banner.classList.add("hidden");
    document.getElementById("quiz-retake-btn").classList.add("hidden");
    listEl.innerHTML = "";
    return;
  }

  emptyEl.classList.add("hidden");
  listEl.innerHTML = "";

  const answeredKeys = Object.keys(state.quizAnswers);
  const retakeBtn = document.getElementById("quiz-retake-btn");
  if (answeredKeys.length) {
    const score = answeredKeys.filter(
      (i) => state.quizAnswers[i] === state.quizQuestions[i].correct_option
    ).length;
    banner.textContent = `Score: ${score} / ${state.quizQuestions.length} (${answeredKeys.length} answered)`;
    banner.classList.remove("hidden");
    retakeBtn.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
    retakeBtn.classList.add("hidden");
  }

  state.quizQuestions.forEach((q, qIdx) => {
    const card = document.createElement("div");
    card.className = "quiz-q-card";
    const h4 = document.createElement("h4");
    h4.textContent = `Q${qIdx + 1}. ${q.question}`;
    card.appendChild(h4);

    const opts = document.createElement("div");
    opts.className = "quiz-opts";
    const chosen = state.quizAnswers[qIdx];

    q.options.forEach((optText) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quiz-opt";
      btn.textContent = optText;
      if (chosen !== undefined) {
        btn.disabled = true;
        if (optText === q.correct_option) btn.classList.add("correct");
        else if (optText === chosen) btn.classList.add("wrong");
      } else {
        btn.onclick = () => {
          state.quizAnswers[qIdx] = optText;
          renderQuiz();
          syncWorkspacePatch({ quiz_answers: state.quizAnswers });
        };
      }
      opts.appendChild(btn);
    });
    card.appendChild(opts);

    if (chosen !== undefined) {
      const exp = document.createElement("div");
      exp.className = "quiz-explain";
      exp.innerHTML = `<strong>${chosen === q.correct_option ? "✅ Correct!" : "❌ Incorrect."}</strong> ${escapeHtml(q.explanation)}`;
      const citeBtn = buildSingleCiteButton(q.citation, q.explanation);
      if (citeBtn) {
        citeBtn.style.marginTop = "0.5rem";
        exp.appendChild(document.createElement("br"));
        exp.appendChild(citeBtn);
      }
      card.appendChild(exp);
    }

    listEl.appendChild(card);
  });
}

function wireEvents() {
  document.getElementById("nav-brand").onclick = (e) => {
    e.preventDefault();
    showView("home");
  };
  document.querySelector('[data-nav="home"]').onclick = () => showView("home");
  document.getElementById("back-home-btn").onclick = () => showView("home");

  const toolsTrigger = document.getElementById("tools-trigger");
  const toolsDropdown = document.getElementById("tools-dropdown");
  toolsTrigger.onclick = (e) => {
    e.stopPropagation();
    toolsDropdown.classList.toggle("open");
  };
  document.addEventListener("click", () => toolsDropdown.classList.remove("open"));

  document.querySelectorAll("[data-open-tool]").forEach((btn) => {
    btn.onclick = () => {
      showView("workspace", btn.dataset.openTool);
      renderWorkspaceState();
    };
  });

  document.querySelectorAll("[data-scroll-home]").forEach((link) => {
    link.onclick = (e) => {
      e.preventDefault();
      showView("home");
      const target = document.getElementById(link.dataset.scrollHome);
      if (target) target.scrollIntoView({ behavior: "smooth" });
    };
  });

  ["nav-launch-btn", "hero-start-btn", "footer-launch-btn"].forEach((id) => {
    document.getElementById(id).onclick = () => {
      showView("workspace", state.activeTool || "chat");
      renderWorkspaceState();
    };
  });

  ["hero-demo-btn", "drop-demo-btn", "side-demo-btn"].forEach((id) => {
    document.getElementById(id).onclick = () => handleLoadDemo("chat");
  });

  document.getElementById("new-session-btn").onclick = async () => {
    await apiFetch("/api/reset", { method: "POST" });
    state.stats = null;
    state.sourceFilter = null;
    markWorkspaceSaved(false);
    resetStudyOutputs();
    renderWorkspaceState();
    updateLandingCtas();
  };

  const sidebar = document.getElementById("ws-sidebar");
  const reopenBtn = document.getElementById("reopen-sidebar-btn");
  document.getElementById("collapse-sidebar-btn").onclick = () => {
    sidebar.classList.add("collapsed");
    reopenBtn.classList.remove("hidden");
  };
  reopenBtn.onclick = () => {
    sidebar.classList.remove("collapsed");
    reopenBtn.classList.add("hidden");
  };

  const fileInput = document.getElementById("pdf-file-input");
  const dropzone = document.getElementById("pdf-dropzone");
  document.getElementById("select-files-btn").onclick = (e) => {
    e.stopPropagation();
    fileInput.click();
  };
  document.getElementById("side-upload-btn").onclick = () => fileInput.click();
  document.getElementById("chat-upload-btn").onclick = () => fileInput.click();
  dropzone.onclick = () => fileInput.click();
  fileInput.onchange = () => {
    handleFileUpload(fileInput.files);
    fileInput.value = "";
  };
  dropzone.ondragover = (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  };
  dropzone.ondragleave = () => dropzone.classList.remove("dragover");
  dropzone.ondrop = (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    handleFileUpload(e.dataTransfer.files);
  };

  document.querySelectorAll(".tool-tab").forEach((btn) => {
    btn.onclick = () => {
      setActiveTool(btn.dataset.tool);
      syncWorkspacePatch({ active_tool: btn.dataset.tool });
    };
  });

  document.getElementById("chat-form").onsubmit = (e) => {
    e.preventDefault();
    const input = document.getElementById("chat-input");
    const val = input.value;
    input.value = "";
    sendChatQuestion(val);
  };

  document.getElementById("toggle-preview-btn").onclick = () => {
    if (state.preview) {
      closePreview();
    } else if (state.stats?.document_names?.length) {
      const targetDoc = state.sourceFilter || state.stats.document_names[0];
      openPreview(targetDoc, 1);
    }
  };
  document.getElementById("preview-close-btn").onclick = closePreview;
  document.getElementById("preview-prev-btn").onclick = () => {
    if (state.preview && state.preview.page > 1) {
      openPreview(state.preview.source, state.preview.page - 1);
    }
  };
  document.getElementById("preview-next-btn").onclick = () => {
    if (state.preview && state.preview.page < state.preview.total) {
      openPreview(state.preview.source, state.preview.page + 1);
    }
  };

  const toggleCardFlip = () => {
    const isFlipped = document.getElementById("fc-card").classList.toggle("flipped");
    const flipBtn = document.getElementById("fc-flip-btn");
    if (flipBtn) flipBtn.textContent = isFlipped ? "🔄 Show Question" : "🔄 Show Answer";
  };

  document.getElementById("fc-generate-btn").onclick = buildFlashcards;
  document.getElementById("fc-scene").onclick = toggleCardFlip;
  document.getElementById("fc-flip-btn").onclick = toggleCardFlip;
  document.getElementById("fc-filter-select").onchange = () => {
    state.cardIndex = 0;
    renderFlashcards();
  };
  document.getElementById("fc-prev-btn").onclick = () => {
    const visible = getVisibleCards();
    if (!visible.length) return;
    state.cardIndex = (state.cardIndex - 1 + visible.length) % visible.length;
    renderFlashcards();
    syncWorkspacePatch({ flashcard_index: state.cardIndex });
  };
  document.getElementById("fc-next-btn").onclick = () => {
    const visible = getVisibleCards();
    if (!visible.length) return;
    state.cardIndex = (state.cardIndex + 1) % visible.length;
    renderFlashcards();
    syncWorkspacePatch({ flashcard_index: state.cardIndex });
  };
  document.getElementById("fc-review-btn").onclick = () => {
    const visible = getVisibleCards();
    if (!visible.length) return;
    state.mastery[visible[state.cardIndex].card_id] = "review";
    state.cardIndex = (state.cardIndex + 1) % visible.length;
    renderFlashcards();
    syncWorkspacePatch({
      flashcard_mastery: state.mastery,
      flashcard_index: state.cardIndex,
    });
  };
  document.getElementById("fc-got-btn").onclick = () => {
    const visible = getVisibleCards();
    if (!visible.length) return;
    state.mastery[visible[state.cardIndex].card_id] = "mastered";
    state.cardIndex = (state.cardIndex + 1) % Math.max(1, getVisibleCards().length);
    renderFlashcards();
    syncWorkspacePatch({
      flashcard_mastery: state.mastery,
      flashcard_index: state.cardIndex,
    });
  };
  document.getElementById("fc-export-btn").onclick = exportFlashcardsMarkdown;

  document.getElementById("sum-generate-btn").onclick = generateSummary;
  document.getElementById("sum-export-btn").onclick = exportSummaryMarkdown;
  document.getElementById("quiz-generate-btn").onclick = generateQuiz;
  document.getElementById("quiz-retake-btn").onclick = () => {
    state.quizAnswers = {};
    renderQuiz();
    syncWorkspacePatch({ quiz_answers: {} });
  };

  document.getElementById("nav-mode-badge").onclick = openModeModal;
  document.getElementById("side-mode-pill").onclick = openModeModal;
  document.getElementById("mode-modal-close").onclick = closeModeModal;
  document.getElementById("mode-cancel-btn").onclick = closeModeModal;
  document.getElementById("mode-modal").onclick = (e) => {
    if (e.target.id === "mode-modal") closeModeModal();
  };
  document.getElementById("choice-offline").onclick = () => {
    state.selectedModeDraft = "offline";
    syncModeModalUi();
  };
  document.getElementById("choice-online").onclick = () => {
    state.selectedModeDraft = "online";
    syncModeModalUi();
  };
  document.getElementById("mode-provider-select").onchange = syncModeModalUi;
  document.getElementById("mode-apply-btn").onclick = applyModeSelection;
}

async function init() {
  wireEvents();
  try {
    const res = await apiFetch("/api/workspace");
    const snapshot = await res.json();
    const status = snapshot.status;
    updateModeUi(status);
    if (status.index_stats) {
      const saved = snapshot.state || {};
      state.stats = status.index_stats;
      state.prompts = status.index_stats.suggested_prompts || [];
      state.sourceFilter = saved.source_filter ?? null;
      state.activeTool = saved.active_tool || "chat";
      renderSavedChatHistory(saved.chat_messages || []);
      state.cards = saved.flashcards || [];
      state.mastery = saved.flashcard_mastery || {};
      state.cardIndex = saved.flashcard_index || 0;
      renderFlashcards();
      if (saved.summary) {
        renderSummaryOutput(saved.summary.answer, saved.summary.sources || [], saved.summary.focus_topic || "");
      }
      state.quizQuestions = saved.quiz_questions || [];
      state.quizAnswers = saved.quiz_answers || {};
      renderQuiz();

      renderWorkspaceState();
      markWorkspaceSaved(true);
      if (state.sourceFilter) {
        selectSourceFilter(state.sourceFilter, false);
      }
      if (window.location.hash === "#workspace") {
        showView("workspace", state.activeTool);
      }
    }
    updateLandingCtas();
  } catch (err) {
    showToast(err.message);
  }
}

init();
