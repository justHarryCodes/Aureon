# Aureon

Aureon is a personal AI assistant you talk to. You sit at your computer, say
“Aureon”, and have a natural conversation that draws on what it remembers about you,
your notes and documents, and the web.

Phase one made it useful. **Phase two makes it capable**: Aureon can now work on your
computer for you, always asking before it changes anything. See
[Phase two: getting work done](#phase-two-getting-work-done) and
[docs/roadmap.md](docs/roadmap.md).

Phase one:

- Natural voice conversations, with follow-ups that don't need the wake word again
- Wake-word detection for “Aureon”
- Long-term memory that learns lasting facts about you as you talk
- A personal knowledge base of your files and notes
- Project-specific knowledge you can switch between
- Basic internet research (DuckDuckGo, no key needed)
- A desktop interface

Everything is free: open-source libraries, plus the free tiers of **Groq** and
**Google Gemini** for the language model. Voice, memory and search of your files all
run on your own computer.

## How it fits together

```
 microphone ─► wake word ─► speech-to-text ─► Assistant ─► text-to-speech ─► speakers
                                                  │
                     ┌────────────────────────────┼─────────────────────────┐
                     ▼                            ▼                         ▼
            Language model router        Memory + knowledge base       Web research
            (Groq, falls back to          (SQLite + local embeddings)   (DuckDuckGo)
             Gemini)
```

The desktop window is a local web app (FastAPI + a small HTML/JS page) shown in a
native window by pywebview. The same local API can later sit behind a Tauri app, a
phone, or a robot. More detail in [docs/architecture.md](docs/architecture.md).

## Set up on Windows

You need about 2 GB of free disk space for the speech models.

### 1. Install Python 3.11

Download **Python 3.11** from [python.org](https://www.python.org/downloads/windows/)
and tick **“Add python.exe to PATH”** during setup. Python 3.11 is the safest choice:
some speech libraries don't support the newest Python yet.

Check it in a new PowerShell window:

```powershell
py -3.11 --version
```

### 2. Get the code

```powershell
git clone https://github.com/justHarryCodes/Aureon.git
cd Aureon
```

### 3. Create a virtual environment and install

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[all]"
```

If PowerShell refuses to run `Activate.ps1`, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 4. Add your free API keys

```powershell
copy .env.example .env
notepad .env
```

- Groq key: <https://console.groq.com/keys>
- Gemini key: <https://aistudio.google.com/apikey>

Put them in `GROQ_API_KEY=` and `GEMINI_API_KEY=`. One is enough; with both, Aureon
switches to the other when one hits its free limit. Also set `AUREON_USER_NAME` to
what you'd like to be called. `.env` is ignored by git, so your keys stay on your PC.

### 5. Download a natural voice

```powershell
aureon get-voice
```

This saves the free Piper voice `en_US-lessac-medium` into `models\piper`. For a
British voice, try `aureon get-voice en_GB-alan-medium` and update `PIPER_VOICE` in
`.env`. Until a voice is downloaded, Aureon uses the built-in Windows voices.

### 6. Check everything

```powershell
aureon doctor
```

It lists your microphones and tells you how to fix anything that's missing.

### 7. Run Aureon

```powershell
aureon
```

The desktop window opens. Type to chat, or press **Start listening** and say
**“Aureon”** (or “Hey Aureon, what's on my plate today?” in one go). After it answers,
keep talking for a few seconds without the wake word. Say “that's all” to end.

The first run downloads the speech-recognition and memory models (a few hundred MB),
so the first answer takes longer.

## Other ways to run it

| Command | What it does |
| --- | --- |
| `aureon` | Desktop app (same as `aureon desktop`) |
| `aureon desktop --browser` | Open in your browser instead of a window |
| `aureon voice` | Hands-free voice mode in the terminal |
| `aureon chat` | Type in the terminal |
| `aureon ingest C:\path\to\notes --project robot` | Add files to the knowledge base |
| `aureon memory` / `aureon memory add ...` / `aureon memory forget 3` | Manage memories |
| `aureon get-voice [name]` | Download a Piper voice |
| `aureon task "fix the failing test in C:\code\app"` | Plan and carry out a multi-step job |
| `aureon tools` | List Aureon's tools and which ones ask first |
| `aureon audit` | Show the log of every action Aureon tried |
| `aureon workflow list` / `show` / `run name key=value` / `delete` | Saved workflows |
| `aureon lessons` / `lessons add ...` / `lessons forget 2` | What Aureon has learned from you |
| `aureon eval` | Run quality checks and track the score over time |
| `aureon doctor` | Check your setup |

Global options go before the command, for example `aureon --env D:\aureon.env chat`.

## Phase two: getting work done

Ask Aureon to do something, by voice or text, and it can now use tools to do it:

| Capability | What Aureon can do |
| --- | --- |
| **Coding and debugging** | Read, search, write and edit files; run Python, PowerShell commands and your tests; read git status, diffs and history |
| **Browser automation** | Open pages in its own Edge window, read them, list the links and buttons, click, type and take screenshots. It never types into password fields |
| **Computer and screen** | Take screenshots, ask Gemini what's on screen, click, type, press shortcuts, scroll and open files or apps |
| **Documents** | Read PDF, Word, Excel, PowerPoint and CSV files; answer questions about long documents; compare two documents; summarise tables; write Word documents and spreadsheets |
| **Specialist agents** | A researcher, a software engineer, a computer operator and an analyst, each with only the tools its job needs |
| **Task planning** | `aureon task` (or a big request in chat) makes a plan of up to 8 steps, shows it to you, and runs each step with the right specialist |
| **Workflows** | Save a repeatable routine (tools, prompts and tasks with inputs) and run it by name |
| **Learning** | When you correct Aureon (“no, use PowerShell”), or give an answer a thumbs-down with a reason, it saves a lesson and follows it next time. `aureon eval` scores it on a set of checks |

### Permissions: Aureon asks first

Every tool has a risk level. Aureon runs **read-only** tools (reading files, searching,
reading web pages, screenshots) without asking. It **asks you first** before it:

- writes, edits or creates files
- runs code or commands, or opens files and apps
- clicks or types on your screen or in its browser
- sends a screenshot to the vision model

You answer in the desktop window (**Allow**, **Allow for this session**, **Don't allow**),
in the terminal (y / a / n), or by voice (“yes”, “always”, “no”). If nobody answers
within `APPROVAL_TIMEOUT` seconds, the answer is no. Reading a sensitive file such as
`.env`, an SSH key or a credentials file always asks, and destructive commands such as
`rm -rf`, `del /s`, `format`, `git push --force` or `Remove-Item -Recurse` always ask,
even if you allowed them.

To skip the question for things you trust, add them to `TOOL_ALLOWLIST` in `.env`,
separated by `;`. Each entry is a tool name, or a tool name and a target pattern:

```ini
# Let Aureon edit files in one project and run git status without asking
TOOL_ALLOWLIST=write_file:C:/Users/you/code/myapp/*;edit_file:C:/Users/you/code/myapp/*;run_command:git status*
# Never let Aureon control the mouse and keyboard
TOOL_DENYLIST=mouse_click;type_text;press_keys
```

Every action, allowed or not, goes in the **Activity log** tab (or `aureon audit`),
with API keys and passwords hidden.

Relative paths point to the workspace folder (`AUREON_WORKSPACE`, by default
`.\workspace`). Aureon can still work in other folders when you give a full path.

### Setting up the new capabilities

`pip install -e ".[all]"` installs everything. Then:

- **Browser**: Aureon uses the Microsoft Edge already on your PC. If Edge won't start,
  run `python -m playwright install chromium` once.
- **Screen understanding** needs `GEMINI_API_KEY` (Groq's free models can't see images).
- Run `aureon doctor` to check each part.

### What's tested where

The automated tests (`pytest`) run every tool with fakes for the models, browser,
mouse and screen, on Linux. These still need trying on your Windows PC:

- real tool calling with Groq and Gemini (model behaviour varies)
- the browser with your installed Edge
- screenshots, mouse and keyboard control
- PowerShell commands
- answering approvals by voice, and the approval window in the desktop app

## Memory and knowledge

- **Memory** is what Aureon knows about you. Say “remember that my sister's name is
  Ese” to save something directly. Aureon also picks up lasting facts from normal
  conversation (turn this off with `MEMORY_AUTO_EXTRACT=false`). You can see and
  delete everything in the **Memory** tab.
- **Knowledge** is your documents and notes: text, Markdown, code, PDF, Word, Excel,
  PowerPoint and CSV files. Add a
  file or folder in the **Knowledge** tab or with `aureon ingest`.
- **Projects** keep knowledge separate. Set a project in the sidebar (or
  `AUREON_PROJECT` in `.env`), and Aureon searches that project's files plus your
  general knowledge.

Everything is stored in `data\aureon.db` on your computer. Back up that file to keep
Aureon's memory.

## Tuning the voice

| Setting | What to try |
| --- | --- |
| `STT_BACKEND=groq` | Much faster and more accurate listening on a slower PC; uses your free Groq key |
| `WHISPER_MODEL=small.en` | Better local recognition, slower |
| `FOLLOW_UP_SECONDS=0` | Always require the wake word |
| `INPUT_DEVICE=2` | Pick a specific microphone (numbers come from `aureon doctor`) |
| `WAKE_ENGINE=openwakeword` | Lighter wake-word detection; see [docs/wake-word.md](docs/wake-word.md) |

Headphones help: with speakers, Aureon can hear its own voice during follow-ups.

## Development

```powershell
pip install -e ".[dev]"
pytest
ruff check .
```

The tests cover the model providers (including tool calling), memory, knowledge base,
research, the agent's reasoning loop, every tool and the permission checks, specialist
agents and planning, workflows, learning, wake-phrase matching, speech endpointing,
the voice loop and the desktop API. They use fakes in place of the microphone and real models, so they run
anywhere.

## Troubleshooting

- **“No language model key”**: add `GROQ_API_KEY` or `GEMINI_API_KEY` to `.env`.
- **A model name stops working**: Groq and Gemini retire models over time. Check the
  model list in each console and update `GROQ_MODEL` or `GEMINI_MODEL`.
- **Aureon doesn't wake**: run `aureon -v voice` to see what it hears. Speak a little
  closer, or add how it spells your pronunciation to `WAKE_WORDS`.
- **The window doesn't open**: install the
  [Microsoft Edge WebView2 runtime](https://developer.microsoft.com/microsoft-edge/webview2/),
  or use `aureon desktop --browser`.
- **Aureon says an action wasn't allowed**: it asked and got no answer. Keep the
  desktop window open, answer in the terminal, or add the action to `TOOL_ALLOWLIST`.
- **The browser won't start**: run `python -m playwright install chromium`, then set
  `BROWSER_CHANNEL=chromium` to use Playwright's own Chromium instead of Edge.
- **`pip install` fails building a package**: make sure you're on Python 3.11 in the
  virtual environment (`python --version`).
