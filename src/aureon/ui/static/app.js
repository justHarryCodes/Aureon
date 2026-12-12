const $ = (id) => document.getElementById(id);
const STATE_LABELS = {
  idle: "Ready", listening: "Listening…", transcribing: "Catching that…",
  thinking: "Thinking…", searching: "Searching the web…", speaking: "Speaking…",
  stopped: "Voice off",
};
let voiceRunning = false;

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || response.statusText);
  return data;
}

function setState(state) {
  if (!STATE_LABELS[state]) return;
  $("state").textContent = STATE_LABELS[state];
  $("orb").className = "orb " + (state === "idle" && !voiceRunning ? "idle" : state);
}

function addMessage(role, text, sources = []) {
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.textContent = text;
  if (sources.length) {
    const box = document.createElement("div");
    box.className = "sources";
    box.textContent = "Sources:";
    sources.slice(0, 5).forEach((url) => {
      const a = document.createElement("a");
      a.href = url; a.textContent = url; a.target = "_blank"; a.rel = "noopener";
      box.appendChild(a);
    });
    div.appendChild(box);
  }
  $("messages").appendChild(div);
  $("messages").scrollTop = $("messages").scrollHeight;
}

function connectEvents() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (msg) => {
    const data = JSON.parse(msg.data);
    if (data.event === "heard" && data.source !== "text") addMessage("user", data.text);
    else if (data.event === "reply" && data.source !== "text") addMessage("assistant", data.text, data.sources || []);
    else if (data.event === "wake") setState("listening");
    else if (data.event === "error") addMessage("system", "Voice error: " + data.text);
    else if (data.event === "stopped") { voiceRunning = false; updateVoiceButton(); setState("stopped"); }
    else setState(data.event);
  };
  ws.onclose = () => setTimeout(connectEvents, 1500);
}

function updateVoiceButton() {
  $("voiceBtn").textContent = voiceRunning ? "Stop listening" : "Start listening";
}

async function refreshStatus() {
  const s = await api("/api/status");
  $("name").textContent = s.name;
  document.title = s.name;
  voiceRunning = s.voice_running;
  updateVoiceButton();
  setState(s.state);
  $("project").value = s.project || "";
  $("projects").replaceChildren(...s.projects.map((p) => {
    const option = document.createElement("option");
    option.value = p;
    return option;
  }));
  $("health").textContent = s.llm_ready
    ? `Memory search: ${s.embedder}`
    : "No language model key found. Add GROQ_API_KEY or GEMINI_API_KEY to .env.";
}

$("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("chatInput").value.trim();
  if (!text) return;
  $("chatInput").value = "";
  addMessage("user", text);
  try {
    const reply = await api("/api/chat", { method: "POST", body: { text, project: $("project").value } });
    addMessage("assistant", reply.text, reply.sources);
  } catch (err) {
    addMessage("system", err.message);
  }
});

$("voiceBtn").addEventListener("click", async () => {
  $("voiceBtn").disabled = true;
  try {
    const r = await api(voiceRunning ? "/api/voice/stop" : "/api/voice/start", { method: "POST" });
    voiceRunning = r.running;
    setState(voiceRunning ? "idle" : "stopped");
    if (voiceRunning) addMessage("system", "Listening for your wake word.");
  } catch (err) {
    addMessage("system", err.message);
  }
  updateVoiceButton();
  $("voiceBtn").disabled = false;
});

$("newChat").addEventListener("click", async () => {
  await api("/api/conversation/new", { method: "POST" });
  $("messages").innerHTML = "";
  addMessage("system", "New conversation started. I still remember what you've told me.");
});

document.querySelectorAll(".tabs button").forEach((btn) =>
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    btn.classList.add("active");
    $("tab-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "memory") loadMemories();
    if (btn.dataset.tab === "knowledge") loadDocuments();
  })
);

function listItem(text, meta, onDelete) {
  const li = document.createElement("li");
  const span = document.createElement("div");
  span.textContent = text;
  if (meta) {
    const m = document.createElement("span");
    m.className = "meta"; m.textContent = " · " + meta;
    span.appendChild(m);
  }
  const del = document.createElement("button");
  del.className = "danger"; del.textContent = "Forget";
  del.onclick = onDelete;
  li.append(span, del);
  return li;
}

async function loadMemories() {
  const items = await api("/api/memories");
  const list = $("memoryList");
  list.innerHTML = "";
  if (!items.length) list.innerHTML = '<p class="muted">Nothing yet. Tell me about yourself!</p>';
  items.forEach((m) =>
    list.appendChild(listItem(m.content, m.kind, async () => {
      await api(`/api/memories/${m.id}`, { method: "DELETE" });
      loadMemories();
    }))
  );
}

$("memoryForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const content = $("memoryInput").value.trim();
  if (!content) return;
  await api("/api/memories", { method: "POST", body: { content } });
  $("memoryInput").value = "";
  loadMemories();
});

async function loadDocuments() {
  const docs = await api("/api/knowledge");
  const list = $("docList");
  list.innerHTML = "";
  docs.forEach((d) =>
    list.appendChild(listItem(d.title, `${d.project || "general"} · ${d.chunks} chunks`, async () => {
      await api(`/api/knowledge/${d.id}`, { method: "DELETE" });
      loadDocuments();
    }))
  );
}

$("ingestForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const path = $("ingestPath").value.trim();
  if (!path) return;
  $("ingestResult").textContent = "Reading…";
  try {
    const r = await api("/api/knowledge/ingest", { method: "POST", body: { path, project: $("project").value } });
    $("ingestResult").textContent =
      `Added ${r.added.length}, skipped ${r.skipped.length}, failed ${r.failed.length}.`;
    loadDocuments(); refreshStatus();
  } catch (err) {
    $("ingestResult").textContent = err.message;
  }
});

$("noteForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const title = $("noteTitle").value.trim() || "Note";
  const text = $("noteText").value.trim();
  if (!text) return;
  await api("/api/knowledge/note", { method: "POST", body: { title, text, project: $("project").value } });
  $("noteTitle").value = ""; $("noteText").value = "";
  loadDocuments();
});

refreshStatus().catch((err) => addMessage("system", err.message));
connectEvents();
addMessage("system", "Hi! Type below, or press Start listening and say my name.");
