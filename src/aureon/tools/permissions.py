"""Decides whether Aureon may run an action now, must ask you, or must not.

The rules, in order:

1. Anything matching your denylist is refused.
2. Read-only actions run without asking, unless they touch something sensitive
   (key files, ``.env``, browser password stores...), which asks.
3. Obviously destructive commands (``rm -rf``, ``format``, ``git push --force``...) always
   ask, even if you allowlisted the tool.
4. Anything matching your allowlist, or that you allowed "for this session", runs.
5. Everything else asks you. With nobody there to answer, it is refused.

Allowlist and denylist entries look like ``tool_name`` or ``tool_name:target`` where
both parts may use ``*`` wildcards, for example ``write_file:C:/Users/me/code/*`` or
``run_command:git status*``.
"""

from __future__ import annotations

import fnmatch
import os
import re
import threading
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Decision(str, Enum):
    ALLOW = "allow"  # this one time
    ALLOW_SESSION = "allow_session"  # this tool on this target until Aureon restarts
    DENY = "deny"


@dataclass
class ActionRequest:
    tool: str
    risk: str
    target: str
    summary: str
    arguments: dict
    preview: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    def describe(self) -> str:
        lines = [self.summary]
        if self.preview:
            lines.append(self.preview)
        return "\n".join(lines)


Approver = Callable[[ActionRequest], Decision]

SENSITIVE_PATTERNS = [
    "*/.env",
    "*/.env.*",
    "*/.ssh/*",
    "*/.aws/*",
    "*/.gnupg/*",
    "*id_rsa*",
    "*id_ed25519*",
    "*.pem",
    "*.key",
    "*.pfx",
    "*.kdbx",
    "*credentials*",
    "*secrets*",
    "*password*",
    "*/login data",
    "*/cookies",
    "*/appdata/*/microsoft/credentials/*",
    "*/appdata/*/microsoft/protect/*",
]

ALWAYS_ASK = re.compile(
    r"(\brm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r|\bdel\s+/[sq]|\brmdir\s+/s|\bformat\s+[a-z]:"
    r"|remove-item\b.*-recurse|\bgit\s+push\b.*(--force|-f\b)|\bgit\s+reset\s+--hard|\bgit\s+clean\s+-[a-z]*f"
    r"|\bshutdown\b|\brestart-computer\b|\bstop-computer\b|\breg\s+(delete|add)\b|\bdiskpart\b|\bmkfs\b"
    r"|\bdd\s+if=|\bcipher\s+/w|\bbcdedit\b|\bvssadmin\b|set-executionpolicy|\bnetsh\b|\bicacls\b"
    r"|\btakeown\b|\bsc\s+(delete|config)\b|\bschtasks\b)",
    re.IGNORECASE,
)


def _norm(value: str) -> str:
    value = value.replace("\\", "/")
    return value.lower() if os.name == "nt" else value


def _expand_entry(entry: str) -> tuple[str, str | None]:
    tool, sep, target = entry.strip().partition(":")
    if not sep:
        return tool.strip(), None
    target = target.strip()
    if target.startswith(("./", ".\\", "~")) or target in {".", "~"}:
        star = target.endswith("*")
        base = target.rstrip("*").rstrip("/\\") or "."
        target = str(Path(base).expanduser().resolve()) + ("/*" if star else "")
    return tool.strip(), target


def matches(entry: str, tool: str, target: str) -> bool:
    tool_glob, target_glob = _expand_entry(entry)
    if not fnmatch.fnmatchcase(tool, tool_glob):
        return False
    if target_glob is None:
        return True
    return fnmatch.fnmatchcase(_norm(target), _norm(target_glob))


def is_sensitive(target: str) -> bool:
    norm = _norm(target).lower()
    return any(fnmatch.fnmatchcase(norm, pattern) for pattern in SENSITIVE_PATTERNS)


@dataclass
class Verdict:
    allowed: bool
    reason: str
    asked: bool = False


class PermissionPolicy:
    def __init__(
        self,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        approver: Approver | None = None,
        auto_allow_risks: Iterable[str] = ("read",),
    ) -> None:
        self.allowlist = [e for e in allowlist if e.strip()]
        self.denylist = [e for e in denylist if e.strip()]
        self.session_allow: list[str] = []
        self.approver = approver
        self.auto_allow_risks = set(auto_allow_risks)
        self._lock = threading.Lock()

    def needs_approval(self, request: ActionRequest) -> tuple[bool, str]:
        """Return (must ask, why) without asking. Raises nothing; denylist is checked in ``check``."""
        if request.risk in self.auto_allow_risks:
            if request.target and is_sensitive(request.target):
                return True, "it touches a sensitive file"
            return False, "read-only"
        if request.target and ALWAYS_ASK.search(request.target):
            return True, "it could destroy data or change your system"
        entries = [*self.allowlist, *self.session_allow]
        if any(matches(e, request.tool, request.target) for e in entries):
            return False, "on your allowlist"
        return True, f"it {_RISK_WORDS.get(request.risk, 'acts on your computer')}"

    def check(self, request: ActionRequest) -> Verdict:
        if any(matches(e, request.tool, request.target) for e in self.denylist):
            return Verdict(False, "blocked by your denylist")
        ask, why = self.needs_approval(request)
        if not ask:
            return Verdict(True, why)
        if self.approver is None:
            return Verdict(False, f"needs your approval because {why}, and nobody was there to approve it")
        try:
            decision = Decision(self.approver(request))
        except Exception as exc:  # an approver that breaks must never mean yes
            return Verdict(False, f"approval failed: {exc}", asked=True)
        if decision == Decision.ALLOW_SESSION:
            if ALWAYS_ASK.search(request.target or "") or (
                request.risk in self.auto_allow_risks and is_sensitive(request.target)
            ):
                return Verdict(True, "you allowed it once (this kind always asks)", asked=True)
            with self._lock:
                self.session_allow.append(
                    f"{request.tool}:{_escape(request.target)}" if request.target else request.tool
                )
            return Verdict(True, "you allowed it for this session", asked=True)
        if decision == Decision.ALLOW:
            return Verdict(True, "you allowed it", asked=True)
        return Verdict(False, "you said no", asked=True)


def _escape(target: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", target)


_RISK_WORDS = {
    "write": "changes files",
    "execute": "runs code or commands",
    "control": "clicks or types for you",
    "share": "sends your data to an online service",
    "send": "sends something in your name",
}


def console_approver(request: ActionRequest) -> Decision:
    """Ask in the terminal. 'a' allows this tool on this target for the rest of the session."""
    print(f"\n[Aureon wants to {request.summary}]")
    if request.preview:
        print(request.preview)
    while True:
        try:
            answer = input("Allow? [y]es / [n]o / [a]lways this session: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return Decision.DENY
        if answer in {"y", "yes"}:
            return Decision.ALLOW
        if answer in {"a", "always"}:
            return Decision.ALLOW_SESSION
        if answer in {"n", "no", ""}:
            return Decision.DENY


def deny_all(request: ActionRequest) -> Decision:
    return Decision.DENY
