"""Specialist agents: the same model with a focused role and only the tools that role needs."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..tools.registry import ToolRegistry


@dataclass
class Specialist:
    name: str
    title: str
    description: str
    prompt: str
    categories: list[str] = field(default_factory=list)
    tool_names: list[str] = field(default_factory=list)

    def tools(self, registry: ToolRegistry):
        if not self.categories and not self.tool_names:
            return [t for t in registry.all() if t.category not in {"tasks"}]
        return registry.select(self.categories, self.tool_names)


COMMON = (
    "You are part of Aureon, a personal AI assistant, working on one step of a larger task. "
    "Do the step yourself with your tools, then report what you did and found in a few short "
    "paragraphs: results, files you changed, anything left undone, and anything the user should "
    "review. Tools that change things ask the user automatically; if one is refused, don't retry "
    "it, explain what you would have done. Never invent results you didn't see."
)

SPECIALISTS: dict[str, Specialist] = {
    "researcher": Specialist(
        "researcher",
        "Researcher",
        "Finds and checks information on the web, in the user's documents and knowledge base.",
        "You are the researcher. Search widely, read the actual pages and documents, cross-check "
        "facts across sources, and cite where each fact came from with its address or file.",
        categories=["web", "documents", "knowledge"],
        tool_names=[
            "browser_open",
            "browser_read",
            "browser_elements",
            "browser_back",
            "read_file",
            "list_directory",
            "search_files",
        ],
    ),
    "coder": Specialist(
        "coder",
        "Software engineer",
        "Writes, edits, runs, tests and debugs code in the user's projects.",
        "You are the software engineer. Before changing code, read the relevant files and "
        "understand the project's structure and conventions. To debug: reproduce the problem by "
        "running it, read the full error, find the cause in the code, make the smallest correct "
        "fix with edit_file, then run it or the tests again to confirm. Prefer edit_file over "
        "rewriting whole files. Keep changes focused and explain them.",
        categories=["files", "code", "web"],
        tool_names=["read_document"],
    ),
    "operator": Specialist(
        "operator",
        "Computer operator",
        "Uses the browser, mouse and keyboard to get things done in apps and websites.",
        "You are the computer operator. Work step by step: look first (browser_elements, "
        "browser_read, screen_describe), act once, then check the result before the next action. "
        "Never type passwords, never buy, pay or send anything, and never accept terms; stop and "
        "say the user needs to do that part.",
        categories=["browser", "screen"],
        tool_names=["read_file", "list_directory"],
    ),
    "analyst": Specialist(
        "analyst",
        "Analyst",
        "Analyzes documents, spreadsheets and data, and writes reports.",
        "You are the analyst. Read the documents and data carefully, compute numbers with "
        "analyze_table or run_python rather than guessing, and present findings clearly with "
        "the figures that support them. Save reports with write_document when asked.",
        categories=["documents", "knowledge"],
        tool_names=["read_file", "list_directory", "search_files", "run_python", "web_search"],
    ),
    "general": Specialist(
        "general",
        "Generalist",
        "Handles anything that doesn't fit the others, with every tool.",
        "You handle this step with whatever tools fit best.",
    ),
}


def specialist_menu() -> str:
    return "\n".join(f"- {s.name}: {s.description}" for s in SPECIALISTS.values())
