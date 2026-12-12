# Architecture

Aureon is a Python package (`src/aureon`) made of small parts with clear interfaces,
so each one can be swapped as the project grows toward agents, perception and robotics.

| Module | Job | Swap later for |
| --- | --- | --- |
| `llm/` | `LLMProvider` interface; Groq and Gemini providers; `LLMRouter` tries them in order | Ollama or another local model on a Jetson, more cloud providers |
| `memory/store.py` | One SQLite file: conversations, memories, documents, chunks with embeddings | Postgres + pgvector, or sqlite-vec if the data gets large |
| `memory/embeddings.py` | Local fastembed embeddings, with a no-download hashing fallback | Any embedding model |
| `memory/knowledge.py` | Reads files, splits them into chunks, scopes them by project | More file types, live folder watching |
| `tools/research.py` | DuckDuckGo search and page reading | Other search engines |
| `tools/base.py`, `registry.py` | `Tool` (name, JSON schema, risk level), argument checking, the tool registry | — |
| `tools/permissions.py` | `PermissionPolicy`: read-only runs, everything else asks; allowlist, denylist, sensitive files, always-ask commands | Per-project policies |
| `tools/executor.py`, `audit.py` | Checks permission, runs the tool, records it in the `audit_log` table | — |
| `tools/files.py`, `code.py` | Files, Python, shell commands, tests, git | Sandboxed runners |
| `tools/browser.py` | Playwright (Edge on Windows) behind a `BrowserBackend` interface | Other browsers |
| `tools/screen.py` | mss + pyautogui behind a `ScreenBackend` interface; Gemini vision | Local vision models, robot cameras |
| `documents.py`, `tools/documents.py` | PDF, Word, Excel, PowerPoint, CSV reading; long-document Q&A; writing documents | OCR |
| `agents/loop.py` | `ToolAgent`: model asks for tools, executor runs them, repeat | — |
| `agents/specialists.py`, `planner.py` | Specialists with their own tools; `Orchestrator` plans and runs steps; `tasks` table | More specialists |
| `workflows.py` | Saved routines as JSON files in `data/workflows` | Schedules and triggers (2028) |
| `learning.py` | Lessons from corrections and ratings; evaluation harness | Fine-tuning a local model |
| `toolbox.py` | Builds all tools from settings | — |
| `agent.py` | Builds the prompt from memories, lessons and knowledge, runs the tool loop, saves new memories | — |
| `voice/` | Microphone, wake word, speech-to-text, text-to-speech, conversation loop | Streaming speech, barge-in, other voices |
| `ui/` | Local FastAPI server with a WebSocket for live state, plus the HTML page | Tauri shell, phone app, robot screen |
| `runtime.py` | Wires the parts from settings | — |

## A voice turn

1. `Microphone` streams 80 ms frames at 16 kHz.
2. The wake detector watches the frames. The default (`whisper`) waits for a short
   burst of speech, transcribes it with the tiny Whisper model, and fuzzy-matches
   “Aureon” and its usual misspellings. Anything said after the name becomes the
   first question.
3. Otherwise a chime plays and `record_utterance` records until you pause.
4. Speech-to-text (local faster-whisper or Groq Whisper) produces text.
5. `Assistant.ask` builds a system prompt with the date, your relevant memories and
   knowledge, plus recent conversation, and calls the model router.
6. If the model replies `SEARCH: <query>`, Aureon searches the web, reads the top
   pages and asks again (at most twice).
7. The reply is cleaned of markdown and spoken by Piper (or Windows voices).
8. For a few seconds Aureon listens for a follow-up without the wake word.
9. In the background, a small fast model pulls lasting facts from what you said and
   saves them as memories, merging near-duplicates.

## A task with tools

1. `Assistant.ask` gives the model every tool's JSON schema (`chat_tools`).
2. The model asks for a tool. `ToolExecutor` checks the arguments, asks
   `PermissionPolicy`, and if needed asks you through the desktop window, the terminal
   or your voice.
3. The result goes back to the model, which asks for more tools or answers.
4. For a big job, the `run_task` tool hands it to the `Orchestrator`, which plans the
   steps and gives each to a specialist `ToolAgent` with a smaller set of tools.
5. If you correct the answer, `CorrectionLearner` saves a lesson that later prompts
   include.

## Why these choices

- **Python** keeps voice, AI and robotics (ROS 2) in one language.
- **One provider interface** means the free Groq and Gemini keys are interchangeable,
  and a local model can be added without touching the rest.
- **Native tool calling** on Groq (OpenAI style) and Gemini (function declarations),
  with a plain-text JSON protocol as the fallback, so a local model with no tool
  support can still use every tool. With tools turned off, Aureon falls back to the
  phase-one `SEARCH:` signal.
- **Permissions in one place**: every tool goes through the same executor, so nothing
  can change your files or screen without the policy and the audit log seeing it.
- **numpy search over SQLite** avoids native extensions on Windows and is fast at a
  personal scale.
- **A local web UI in a native window** is light and reuses the same API that a
  Tauri app or a robot screen would use later.
