const $ = (id) => document.getElementById(id);
const STATE_LABELS = {
  idle: "Ready", listening: "Listening…", transcribing: "Catching that…",
  thinking: "Thinking…", searching: "Searching the web…", speaking: "Speaking…",
  stopped: "Voice off", working: "Working on a task…",
};
const approvals = [];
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

function addActivity(text) {
  const div = document.createElement("div");
  div.className = "msg activity";
  div.textContent = text;
  $("messages").appendChild(div);
  $("messages").scrollTop = $("messages").scrollHeight;
}

function addFeedback(div) {
  document.querySelectorAll(".msg .actions").forEach((a) => a.remove());
  const bar = document.createElement("div");
  bar.className = "actions";
  const up = document.createElement("button");
  up.textContent = "👍"; up.title = "Good answer";
  const down = document.createElement("button");
  down.textContent = "👎"; down.title = "Not right";
  up.onclick = async () => {
    await api("/api/feedback", { method: "POST", body: { score: 1 } }).catch(() => {});
    up.classList.add("chosen"); down.remove();
  };
  down.onclick = () => {
    const input = document.createElement("input");
    input.placeholder = "What should I have done? (press Enter)";
    input.onkeydown = async (e) => {
      if (e.key !== "Enter") return;
      const r = await api("/api/feedback", { method: "POST", body: { score: 0, comment: input.value } })
        .catch((err) => ({ error: err.message }));
      bar.replaceChildren(Object.assign(document.createElement("span"), {
        textContent: r.lesson ? "Thanks. I'll remember: " + r.lesson : "Thanks for the feedback.",
      }));
    };
    bar.replaceChildren(input);
    input.focus();
  };
  bar.append(up, down);
  div.appendChild(bar);
}

function addMessage(role, text, sources = [], extra = {}) {
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.textContent = text;
  if (extra.files && extra.files.length) {
    const box = document.createElement("div");
    box.className = "tools";
    box.textContent = "Files: " + extra.files.join(", ");
    div.appendChild(box);
  }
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
  if (role === "assistant") addFeedback(div);
  $("messages").appendChild(div);
  $("messages").scrollTop = $("messages").scrollHeight;
}

const RISK_LABELS = {
  write: "Change files", execute: "Run code or a command", control: "Click or type for you",
  share: "Send your data to an online service", send: "Send something in your name", read: "Read something sensitive",
};

function showApproval() {
  const request = approvals[0];
  if (!request) { $("approval").classList.add("hidden"); return; }
  $("approvalRisk").textContent = (RISK_LABELS[request.risk] || request.risk) + " · " + request.tool;
  $("approvalSummary").textContent = "Aureon wants to " + request.summary;
  $("approvalPreview").textContent = request.preview || "";
  $("approval").classList.remove("hidden");
}

async function answerApproval(decision) {
  const request = approvals.shift();
  showApproval();
  if (request) await api(`/api/approvals/${request.id}`, { method: "POST", body: { decision } }).catch(() => {});
}
$("approveOnce").onclick = () => answerApproval("allow");
$("approveSession").onclick = () => answerApproval("allow_session");
$("approveDeny").onclick = () => answerApproval("deny");

function handleWorkEvent(data) {
  if (data.event === "approval") {
    if (!approvals.some((a) => a.id === data.id)) approvals.push(data);
    showApproval();
  } else if (data.event === "approval_closed") {
    const index = approvals.findIndex((a) => a.id === data.id);
    if (index >= 0) { approvals.splice(index, 1); showApproval(); }
  } else if (data.event === "tool_start") {
    addActivity("⚙ " + data.summary);
  } else if (data.event === "tool_denied") {
    addActivity("✋ Not done: " + data.tool + " (" + data.reason + ")");
  } else if (data.event === "plan") {
    const steps = data.steps.map((s, i) => `${i + 1}. ${s.title} (${s.specialist})`).join("\n");
    addActivity("Plan:\n" + steps);
    $("taskProgress").textContent = "Plan: " + data.steps.map((s) => s.title).join(" → ");
  } else if (data.event === "step") {
    addActivity(`Step ${data.index}: ${data.title}`);
    $("taskProgress").textContent = `Working on step ${data.index}: ${data.title}`;
  } else if (data.event === "task_done") {
    $("taskProgress").textContent = "Task " + data.status + ".";
  } else {
    return false;
  }
  return true;
}

function connectEvents() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (msg) => {
    const data = JSON.parse(msg.data);
    if (handleWorkEvent(data)) return;
    if (data.event === "heard" && data.source !== "text") addMessage("user", data.text);
    else if (data.event === "reply" && data.source === "task") addMessage("assistant", data.text, data.sources || []);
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
    ? `Memory search: ${s.embedder}` + (s.tools ? ` · ${s.tools} tools · workspace ${s.workspace}` : "")
    : "No language model key found. Add GROQ_API_KEY or GEMINI_API_KEY to .env.";
  const pending = await api("/api/approvals").catch(() => []);
  pending.forEach((p) => { if (!approvals.some((a) => a.id === p.id)) approvals.push(p); });
  showApproval();
}

$("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("chatInput").value.trim();
  if (!text) return;
  $("chatInput").value = "";
  addMessage("user", text);
  try {
    const reply = await api("/api/chat", { method: "POST", body: { text, project: $("project").value } });
    addMessage("assistant", reply.text, reply.sources, { files: reply.files });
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
    if (btn.dataset.tab === "tasks") loadTasks();
    if (btn.dataset.tab === "lessons") loadLessons();
    if (btn.dataset.tab === "activity") loadAudit();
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

function plainItem(text, detail, className) {
  const li = document.createElement("li");
  const body = document.createElement("div");
  body.textContent = text;
  if (detail) {
    const pre = document.createElement("pre");
    pre.textContent = detail;
    body.appendChild(pre);
  }
  if (className) li.className = className;
  li.appendChild(body);
  return li;
}

async function loadTasks() {
  const [tasks, workflows] = await Promise.all([
    api("/api/tasks").catch(() => []), api("/api/workflows").catch(() => []),
  ]);
  $("taskList").replaceChildren(...tasks.map((t) =>
    plainItem(`${t.goal} · ${t.status}`, (t.summary || "").slice(0, 600))));
  if (!tasks.length) $("taskList").innerHTML = '<p class="muted">No tasks yet.</p>';
  $("workflowList").replaceChildren(...workflows.map((w) => {
    const li = plainItem(`${w.name}${w.inputs.length ? " (" + w.inputs.join(", ") + ")" : ""}`, w.description);
    const run = document.createElement("button");
    run.textContent = "Run";
    run.onclick = async () => {
      const inputs = {};
      for (const name of w.inputs) {
        const value = window.prompt(`Value for ${name}`);
        if (value === null) return;
        inputs[name] = value;
      }
      addMessage("system", `Running workflow ${w.name}…`);
      const r = await api(`/api/workflows/${encodeURIComponent(w.name)}/run`, { method: "POST", body: { inputs } })
        .catch((err) => ({ ok: false, error: err.message, outputs: [] }));
      addMessage("assistant", (r.ok ? "" : "Workflow stopped: " + r.error + "\n\n") + (r.outputs.at(-1) || ""));
    };
    li.appendChild(run);
    return li;
  }));
  if (!workflows.length) $("workflowList").innerHTML = '<p class="muted">No workflows saved yet.</p>';
}

$("taskForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const goal = $("taskGoal").value.trim();
  if (!goal) return;
  $("taskGoal").value = "";
  $("taskProgress").textContent = "Planning…";
  addMessage("user", "Task: " + goal);
  try {
    const r = await api("/api/tasks", { method: "POST", body: { goal } });
    $("taskProgress").textContent = "Task " + r.status + ".";
  } catch (err) {
    $("taskProgress").textContent = err.message;
  }
  loadTasks();
});

async function loadLessons() {
  const lessons = await api("/api/lessons");
  $("lessonList").replaceChildren(...lessons.map((l) =>
    listItem(l.lesson, `${l.source} · used ${l.uses}×`, async () => {
      await api(`/api/lessons/${l.id}`, { method: "DELETE" });
      loadLessons();
    })));
  if (!lessons.length) $("lessonList").innerHTML = '<p class="muted">No lessons yet.</p>';
}

$("lessonForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const lesson = $("lessonInput").value.trim();
  if (!lesson) return;
  await api("/api/lessons", { method: "POST", body: { lesson } });
  $("lessonInput").value = "";
  loadLessons();
});

async function loadAudit() {
  const entries = await api("/api/audit").catch(() => []);
  $("auditList").replaceChildren(...entries.map((e) => plainItem(
    `${e.at.replace("T", " ").slice(0, 19)} · ${e.tool} · ${e.allowed ? (e.ok ? "done" : "failed") : "not allowed"}`,
    `${e.target ? e.target + "\n" : ""}${e.reason}${e.output ? "\n" + e.output.slice(0, 400) : ""}`,
    e.allowed ? "allowed" : "denied",
  )));
  if (!entries.length) $("auditList").innerHTML = '<p class="muted">Nothing yet.</p>';
}

refreshStatus().catch((err) => addMessage("system", err.message));
connectEvents();
addMessage("system", "Hi! Type below, or press Start listening and say my name.");
