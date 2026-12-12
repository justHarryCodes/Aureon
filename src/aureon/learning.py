"""Learning from corrections and evaluations.

- When you correct Aureon ("no, I meant...", "next time use metric"), it turns the
  correction into a short lesson and saves it. Relevant lessons go into the prompt
  for similar requests later, so the same mistake isn't repeated.
- Thumbs up/down in the desktop app, task outcomes and ``aureon eval`` runs are saved
  as evaluations, so you can see whether changes make Aureon better or worse.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .llm import LLMError, LLMProvider, Message
from .memory.store import MemoryStore

log = logging.getLogger(__name__)

LEARNING_SCHEMA = """
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lesson TEXT NOT NULL,
    situation TEXT,
    source TEXT,
    created_at TEXT NOT NULL,
    uses INTEGER NOT NULL DEFAULT 0,
    embedding BLOB,
    embed_model TEXT
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    subject TEXT,
    score REAL NOT NULL,
    comment TEXT,
    details TEXT,
    run_id TEXT
);
"""

CORRECTION_HINT = re.compile(
    r"^\s*(no\b|nope\b|wrong\b|that'?s (not|wrong|incorrect)|not (quite|what)|actually\b|i meant\b|"
    r"you (got|misunderstood|forgot|should(n'?t)?)\b|don'?t (do|say|use)\b|stop\b|instead\b)"
    r"|\b(next time|from now on|in future|in the future|always|never)\b",
    re.IGNORECASE,
)

LESSON_PROMPT = """You help a personal assistant learn from its user's corrections.
Given the user's previous request, the assistant's answer, and the user's new message,
decide whether the new message corrects the assistant or states a lasting preference about
how it should behave. If it does, write one short, general, reusable lesson in the form
"When <situation>, <what to do>." Reply with only JSON:
{"correction": true, "lesson": "...", "situation": "<a few keywords>"}
or {"correction": false}."""

FEEDBACK_PROMPT = """A user rated a personal assistant's answer badly and explained why.
Write one short, general, reusable lesson in the form "When <situation>, <what to do>."
Reply with only JSON: {"lesson": "...", "situation": "<a few keywords>"}."""

DUPLICATE_LESSON = 0.9


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_object(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


@dataclass
class Lesson:
    id: int
    lesson: str
    situation: str
    source: str
    created_at: str
    uses: int
    score: float = 0.0


@dataclass
class EvalSummary:
    kind: str
    count: int
    mean: float | None
    recent: list[dict] = field(default_factory=list)


class LearningStore:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.db = store.db
        self._lock = store._lock
        with self._lock:
            self.db.executescript(LEARNING_SCHEMA)
            self.db.commit()

    # ---- lessons ----------------------------------------------------------------
    def _vector(self, text: str) -> np.ndarray:
        return self.store.embedder.embed_one(text)

    def add_lesson(self, lesson: str, situation: str = "", source: str = "user") -> int:
        lesson = lesson.strip()
        if not lesson:
            raise ValueError("A lesson can't be empty")
        vector = self._vector(f"{situation} {lesson}")
        for existing in self.relevant(f"{situation} {lesson}", k=1, min_score=DUPLICATE_LESSON):
            with self._lock:
                self.db.execute(
                    "UPDATE lessons SET lesson = ?, situation = ?, embedding = ?, embed_model = ?"
                    " WHERE id = ?",
                    (lesson, situation, MemoryStore._to_blob(vector), self.store.embedder.name, existing.id),
                )
                self.db.commit()
            return existing.id
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO lessons (lesson, situation, source, created_at, embedding, embed_model)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (lesson, situation, source, _now(), MemoryStore._to_blob(vector), self.store.embedder.name),
            )
            self.db.commit()
            return int(cur.lastrowid)

    def _rows(self):
        with self._lock:
            rows = self.db.execute("SELECT * FROM lessons").fetchall()
        stale = [r for r in rows if r["embed_model"] != self.store.embedder.name or r["embedding"] is None]
        for r in stale:
            vector = self._vector(f"{r['situation'] or ''} {r['lesson']}")
            with self._lock:
                self.db.execute(
                    "UPDATE lessons SET embedding = ?, embed_model = ? WHERE id = ?",
                    (MemoryStore._to_blob(vector), self.store.embedder.name, r["id"]),
                )
                self.db.commit()
        if stale:
            with self._lock:
                rows = self.db.execute("SELECT * FROM lessons").fetchall()
        return rows

    def relevant(self, query: str, k: int = 4, min_score: float = 0.25) -> list[Lesson]:
        rows = self._rows()
        if not rows or not query.strip():
            return []
        matrix = np.stack([MemoryStore._from_blob(r["embedding"]) for r in rows])
        scores = matrix @ self._vector(query)
        order = np.argsort(-scores)[:k]
        return [self._lesson(rows[i], float(scores[i])) for i in order if float(scores[i]) >= min_score]

    def mark_used(self, lessons: list[Lesson]) -> None:
        if not lessons:
            return
        with self._lock:
            self.db.executemany("UPDATE lessons SET uses = uses + 1 WHERE id = ?", [(x.id,) for x in lessons])
            self.db.commit()

    @staticmethod
    def _lesson(row, score: float = 0.0) -> Lesson:
        return Lesson(
            row["id"],
            row["lesson"],
            row["situation"] or "",
            row["source"] or "",
            row["created_at"],
            row["uses"],
            score,
        )

    def list_lessons(self) -> list[Lesson]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM lessons ORDER BY id DESC").fetchall()
        return [self._lesson(r) for r in rows]

    def delete_lesson(self, lesson_id: int) -> bool:
        with self._lock:
            cur = self.db.execute("DELETE FROM lessons WHERE id = ?", (lesson_id,))
            self.db.commit()
            return cur.rowcount > 0

    # ---- evaluations ------------------------------------------------------------
    def record_eval(
        self,
        kind: str,
        subject: str,
        score: float,
        comment: str = "",
        details: dict | None = None,
        run_id: str | None = None,
    ) -> int:
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO evaluations (at, kind, subject, score, comment, details, run_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    _now(),
                    kind,
                    subject[:2000],
                    float(score),
                    comment,
                    json.dumps(details or {}, default=str),
                    run_id,
                ),
            )
            self.db.commit()
            return int(cur.lastrowid)

    def summary(self, kind: str, recent: int = 5) -> EvalSummary:
        with self._lock:
            row = self.db.execute(
                "SELECT COUNT(*), AVG(score) FROM evaluations WHERE kind = ?", (kind,)
            ).fetchone()
            rows = self.db.execute(
                "SELECT at, subject, score, comment FROM evaluations WHERE kind = ? ORDER BY id DESC LIMIT ?",
                (kind, recent),
            ).fetchall()
        return EvalSummary(kind, row[0], row[1], [dict(r) for r in rows])

    def eval_runs(self, limit: int = 10) -> list[dict]:
        with self._lock:
            rows = self.db.execute(
                "SELECT run_id, MIN(at) AS at, COUNT(*) AS cases, AVG(score) AS pass_rate FROM evaluations "
                "WHERE kind = 'eval' AND run_id IS NOT NULL GROUP BY run_id ORDER BY MIN(id) DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


class CorrectionLearner:
    """Turns corrections and bad ratings into lessons, using the small fast model."""

    def __init__(self, llm: LLMProvider, learning: LearningStore) -> None:
        self.llm = llm
        self.learning = learning

    @staticmethod
    def looks_like_correction(text: str) -> bool:
        return bool(CORRECTION_HINT.search(text))

    def maybe_learn(self, user_text: str, previous_request: str, previous_answer: str) -> str | None:
        if not previous_answer or not self.looks_like_correction(user_text):
            return None
        try:
            raw = self.llm.chat(
                [
                    Message("system", LESSON_PROMPT),
                    Message(
                        "user",
                        f"Previous request: {previous_request}\n"
                        f"Assistant's answer: {previous_answer[:1500]}\n"
                        f"User's new message: {user_text}",
                    ),
                ],
                temperature=0.0,
                max_tokens=200,
                fast=True,
            )
        except LLMError as exc:
            log.info("Lesson extraction skipped: %s", exc)
            return None
        data = _json_object(raw)
        lesson = str(data.get("lesson", "")).strip()
        if not data.get("correction") or not lesson:
            return None
        self.learning.add_lesson(lesson, str(data.get("situation", "")), source="correction")
        return lesson

    def learn_from_feedback(self, request: str, answer: str, comment: str) -> str | None:
        if not comment.strip():
            return None
        try:
            raw = self.llm.chat(
                [
                    Message("system", FEEDBACK_PROMPT),
                    Message(
                        "user", f"Request: {request}\nAnswer: {answer[:1500]}\nWhy it was bad: {comment}"
                    ),
                ],
                temperature=0.0,
                max_tokens=200,
                fast=True,
            )
        except LLMError as exc:
            log.info("Lesson from feedback skipped: %s", exc)
            return None
        data = _json_object(raw)
        lesson = str(data.get("lesson", "")).strip()
        if not lesson:
            return None
        self.learning.add_lesson(lesson, str(data.get("situation", "")), source="feedback")
        return lesson


# ---- evaluation harness -------------------------------------------------------------


@dataclass
class EvalCase:
    name: str
    prompt: str
    expect_all: list[str] = field(default_factory=list)
    expect_any: list[str] = field(default_factory=list)
    forbid: list[str] = field(default_factory=list)
    expect_regex: str = ""
    expect_tool: str = ""


@dataclass
class EvalResult:
    case: str
    passed: bool
    answer: str
    problems: list[str]
    tools: list[str]


def load_cases(path: str | Path) -> list[EvalCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in data]


def check_case(case: EvalCase, answer: str, tools: list[str]) -> list[str]:
    low = answer.lower()
    problems = [f"missing '{w}'" for w in case.expect_all if w.lower() not in low]
    if case.expect_any and not any(w.lower() in low for w in case.expect_any):
        problems.append(f"none of {case.expect_any}")
    problems += [f"says '{w}'" for w in case.forbid if w.lower() in low]
    if case.expect_regex and not re.search(case.expect_regex, answer, re.IGNORECASE | re.DOTALL):
        problems.append(f"doesn't match /{case.expect_regex}/")
    if case.expect_tool and case.expect_tool not in tools:
        problems.append(f"didn't use {case.expect_tool}")
    return problems


def run_evals(
    assistant, cases: list[EvalCase], learning: LearningStore | None = None
) -> tuple[str, list[EvalResult]]:
    """Run each case in a fresh conversation and score it. Returns (run id, results)."""
    run_id = uuid.uuid4().hex[:8]
    results = []
    for case in cases:
        assistant.new_conversation()
        reply = assistant.ask(case.prompt, extract_in_background=False, learn=False)
        problems = check_case(case, reply.text, reply.tools_used)
        result = EvalResult(case.name, not problems, reply.text, problems, reply.tools_used)
        results.append(result)
        if learning is not None:
            learning.record_eval(
                "eval",
                case.name,
                1.0 if result.passed else 0.0,
                "; ".join(problems),
                {"answer": reply.text[:1000], "tools": reply.tools_used},
                run_id=run_id,
            )
    assistant.new_conversation()
    return run_id, results
