# Architecture

Aureon is a Python package (`src/aureon`) made of small parts with clear interfaces,
so each one can be swapped as the project grows toward agents, perception and robotics.

| Module | Job | Swap later for |
| --- | --- | --- |
| `llm/` | `LLMProvider` interface; Groq and Gemini providers; `LLMRouter` tries them in order | Ollama or another local model on a Jetson, more cloud providers |
| `memory/store.py` | One SQLite file: conversations, memories, documents, chunks with embeddings | Postgres + pgvector, or sqlite-vec if the data gets large |
| `memory/embeddings.py` | Local fastembed embeddings, with a no-download hashing fallback | Any embedding model |
| `memory/knowledge.py` | Reads files, splits them into chunks, scopes them by project | More file types, live folder watching |
| `tools/research.py` | DuckDuckGo search and page reading | More tools (browser automation in 2027) |
| `agent.py` | Builds the prompt from memories and knowledge, runs the search loop, saves new memories | A planner with multiple specialist agents |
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

## Why these choices

- **Python** keeps voice, AI and robotics (ROS 2) in one language.
- **One provider interface** means the free Groq and Gemini keys are interchangeable,
  and a local model can be added without touching the rest.
- **A text-based search signal** (`SEARCH:`) works the same on every provider. Proper
  tool calling comes with the 2027 agent work.
- **numpy search over SQLite** avoids native extensions on Windows and is fast at a
  personal scale.
- **A local web UI in a native window** is light and reuses the same API that a
  Tauri app or a robot screen would use later.
