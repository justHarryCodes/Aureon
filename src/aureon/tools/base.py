"""What a tool is: a named function with a JSON schema and a risk level.

Risk levels decide whether Aureon may act on its own:

- ``read``: looks at something and changes nothing (read a file, search the web).
  Runs without asking, except on sensitive targets such as key files.
- ``write``: changes files on your computer.
- ``execute``: runs code or commands.
- ``control``: clicks or types in a browser or on your screen.
- ``share``: sends your data somewhere new (for example a screenshot to a vision model).
- ``send``: sends a message or posts something in your name.

Everything except ``read`` asks you first, unless you put it on your allowlist.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

Risk = Literal["read", "write", "execute", "control", "share", "send"]
RISKS: tuple[str, ...] = ("read", "write", "execute", "control", "share", "send")


class ToolError(Exception):
    """A problem the model should hear about in plain words (bad path, page not loaded...)."""


@dataclass
class ToolResult:
    ok: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    risk: Risk = "read"
    category: str = "general"
    # What the action touches (a path, command or URL): shown to you and matched by the allowlist.
    target: Callable[[dict], str] | None = None
    # A plain-words description of the action for the approval prompt, e.g. a diff preview.
    preview: Callable[[dict], str] | None = None

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def target_of(self, arguments: dict) -> str:
        if self.target:
            try:
                return str(self.target(arguments))
            except Exception:
                return ""
        return ""

    def preview_of(self, arguments: dict) -> str:
        if self.preview:
            try:
                return str(self.preview(arguments))
            except Exception as exc:
                return f"(could not build a preview: {exc})"
        return ""


def params(required: list[str] | None = None, **props: tuple) -> dict:
    """Build a JSON Schema object: ``params(["path"], path=("string", "File to read"))``.

    Each value is ``(type, description)`` or ``(type, description, extra_schema_dict)``.
    """
    properties: dict[str, dict] = {}
    for name, spec in props.items():
        kind, description, *extra = spec
        prop: dict[str, Any] = {"type": kind, "description": description}
        if extra:
            prop.update(extra[0])
        properties[name] = prop
    return {"type": "object", "properties": properties, "required": list(required or [])}


_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate_arguments(tool: Tool, arguments: dict) -> dict:
    """Check required fields, drop unknown ones, and coerce simple types models get wrong."""
    schema = tool.parameters
    props = schema.get("properties", {})
    clean: dict[str, Any] = {}
    for name, value in (arguments or {}).items():
        if name not in props:
            continue
        kind = props[name].get("type")
        if kind == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value)
        elif kind == "number" and isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass
        elif kind == "boolean" and isinstance(value, str):
            value = value.strip().lower() in {"true", "yes", "1"}
        elif kind == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        expected = _TYPES.get(kind)
        if expected and value is not None and not isinstance(value, expected):
            raise ToolError(f"'{name}' should be a {kind}")
        if kind == "integer" and isinstance(value, bool):
            raise ToolError(f"'{name}' should be an integer")
        enum = props[name].get("enum")
        if enum and value not in enum:
            raise ToolError(f"'{name}' must be one of {enum}")
        clean[name] = value
    missing = [name for name in schema.get("required", []) if clean.get(name) in (None, "")]
    if missing:
        raise ToolError(f"Missing required argument(s): {', '.join(missing)}")
    return clean
