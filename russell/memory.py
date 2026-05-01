"""Persistent experience store for Russell.

Russell is otherwise stateless — every ``run()`` starts from a blank
:class:`~russell.tools.Scratchpad`. :class:`ExperienceStore` adds the
**minimum** memory needed for self-improvement:

* Records every run (topic, model, status, final article, tool calls).
* Accepts a 1–5 user rating + free-form review notes after the fact.
* Retrieves the most similar prior runs for a new topic so the agent can
  see "what worked" / "what didn't" as few-shot examples in its system
  prompt.

Design notes
------------
* SQLite-only — no extra dependency, file lives at
  ``~/.russell/memory.db`` by default. Override via ``RUSSELL_MEMORY_DB``.
* **Thread-safe** via thread-local connections (Python 3.9 + macOS SQLite
  segfaults if a connection is shared across threads). WAL mode is enabled
  so writers don't block readers.
* Similarity is a deliberately-simple Jaccard over word sets — no embedding
  index, no extra dependency. Swap in something smarter by subclassing.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


__all__ = ["ExperienceStore", "PastRun", "default_db_path"]


def default_db_path() -> str:
    """Default location for the experience DB (overridable via env)."""
    env = os.environ.get("RUSSELL_MEMORY_DB")
    if env:
        return env
    return str(Path.home() / ".russell" / "memory.db")


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------
@dataclass
class PastRun:
    """A completed run loaded from the experience store."""
    id: int
    topic: str
    model: Optional[str]
    started_at: str
    finished_at: Optional[str]
    status: str
    article: Optional[str]
    rating: Optional[int]
    notes: Optional[str]
    tool_summary: Dict[str, int]  # action name → call count


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    topic        TEXT NOT NULL,
    model        TEXT,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    status       TEXT NOT NULL DEFAULT 'running',
    article      TEXT,
    rating       INTEGER,
    notes        TEXT
);

CREATE TABLE IF NOT EXISTS tool_calls (
    run_id    INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    step      INTEGER NOT NULL,
    action    TEXT NOT NULL,
    args_json TEXT,
    ok        INTEGER NOT NULL,
    error     TEXT
);

CREATE TABLE IF NOT EXISTS critiques (
    run_id        INTEGER PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    overall_score INTEGER,
    issues_json   TEXT,
    raw_json      TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lessons (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    text        TEXT NOT NULL UNIQUE,
    skill       TEXT NOT NULL DEFAULT 'synthesis',
    source_run  INTEGER REFERENCES runs(id) ON DELETE SET NULL,
    weight      REAL NOT NULL DEFAULT 1.0,
    created_at  TEXT NOT NULL,
    last_seen   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS skill_scores (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    skill       TEXT NOT NULL,
    score       INTEGER NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tool_calls_run    ON tool_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_runs_rating       ON runs(rating);
CREATE INDEX IF NOT EXISTS idx_runs_status       ON runs(status);
CREATE INDEX IF NOT EXISTS idx_lessons_weight    ON lessons(weight);
CREATE INDEX IF NOT EXISTS idx_lessons_skill     ON lessons(skill);
CREATE INDEX IF NOT EXISTS idx_skill_scores_skl  ON skill_scores(skill);
""".strip()


# Words to strip from topic before similarity matching (very rough).
_STOPWORDS = {
    "a", "an", "the", "of", "to", "for", "in", "on", "with", "and", "or",
    "is", "are", "be", "as", "by", "from", "about", "this", "that", "it",
    "write", "writing", "essay", "article", "blog", "post",
    "请", "写", "一篇", "关于", "的", "和", "与", "在", "是",
    "字", "词", "篇", "约",
}
_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def _tokenize(text: str) -> set:
    return {
        t for t in (m.group(0).lower() for m in _TOKEN_RE.finditer(text))
        if len(t) > 1 and t not in _STOPWORDS
    }


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


# ---------------------------------------------------------------------------
# ExperienceStore
# ---------------------------------------------------------------------------
class ExperienceStore:
    """SQLite-backed run history + rating ledger.

    Use as a context manager or call :meth:`close` explicitly. Cheap to
    construct repeatedly — connections are lazy and per-thread.
    """

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or default_db_path()
        Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        # Initialise schema once on the constructor's thread.
        with self._conn() as c:
            c.executescript(_SCHEMA)
            self._migrate(c)

    def _migrate(self, c: sqlite3.Connection) -> None:
        """Bring older DBs up to the current schema (additive only)."""
        cols = {r["name"] for r in
                c.execute("PRAGMA table_info(lessons)").fetchall()}
        if "skill" not in cols:
            c.execute("ALTER TABLE lessons ADD COLUMN skill TEXT NOT NULL "
                      "DEFAULT 'synthesis'")
            c.execute("CREATE INDEX IF NOT EXISTS idx_lessons_skill "
                      "ON lessons(skill)")

    # ------------------------------------------------------------------
    # Connection plumbing
    # ------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        """Return this thread's connection, opening it on first use."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def __enter__(self) -> "ExperienceStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Write API — used by Russell during a run
    # ------------------------------------------------------------------
    def start_run(self, topic: str, model: Optional[str]) -> int:
        cur = self._conn().execute(
            "INSERT INTO runs (topic, model, started_at, status) "
            "VALUES (?, ?, ?, 'running')",
            (topic, model, _iso_now()),
        )
        return int(cur.lastrowid)

    def record_step(self, run_id: int, step: int, action: str,
                    args: Any, observation: Any) -> None:
        ok = 1
        error: Optional[str] = None
        if isinstance(observation, dict) and "error" in observation:
            ok = 0
            error = str(observation.get("error"))[:500]
        self._conn().execute(
            "INSERT INTO tool_calls (run_id, step, action, args_json, ok, error) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, step, action,
             json.dumps(args, ensure_ascii=False, default=str)[:2000],
             ok, error),
        )

    def finish_run(self, run_id: int, *, status: str,
                   article: Optional[str] = None) -> None:
        self._conn().execute(
            "UPDATE runs SET finished_at = ?, status = ?, article = ? "
            "WHERE id = ?",
            (_iso_now(), status, article, run_id),
        )

    # ------------------------------------------------------------------
    # Rating + review API
    # ------------------------------------------------------------------
    def rate(self, run_id: int, rating: int,
             notes: Optional[str] = None) -> None:
        if not 1 <= rating <= 5:
            raise ValueError("rating must be in 1..5")
        self._conn().execute(
            "UPDATE runs SET rating = ?, notes = COALESCE(?, notes) "
            "WHERE id = ?",
            (rating, notes, run_id),
        )

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------
    def get(self, run_id: int) -> Optional[PastRun]:
        row = self._conn().execute(
            "SELECT * FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_pastrun(row)

    def recent(self, limit: int = 20) -> List[PastRun]:
        rows = self._conn().execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_pastrun(r) for r in rows]

    def similar(self, topic: str, *, k: int = 3,
                require_finished: bool = True,
                min_score: float = 0.05) -> List[PastRun]:
        """Return the top-k past runs whose topics overlap most with ``topic``.

        Naïve Jaccard over word sets — no embeddings. Adequate for the
        few-shot use case where we only need "broadly similar" topics.
        """
        target = _tokenize(topic)
        if not target:
            return []
        clauses = ["1 = 1"]
        if require_finished:
            clauses.append("status = 'done'")
        sql = f"SELECT * FROM runs WHERE {' AND '.join(clauses)}"
        rows = self._conn().execute(sql).fetchall()

        scored: List[tuple] = []
        for row in rows:
            score = _jaccard(target, _tokenize(row["topic"]))
            if score >= min_score:
                scored.append((score, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [self._row_to_pastrun(r) for _, r in scored[:k]]

    def stats(self) -> Dict[str, Any]:
        c = self._conn()
        total = c.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        rated = c.execute(
            "SELECT COUNT(*) FROM runs WHERE rating IS NOT NULL"
        ).fetchone()[0]
        avg = c.execute(
            "SELECT AVG(rating) FROM runs WHERE rating IS NOT NULL"
        ).fetchone()[0]
        tool_rows = c.execute(
            "SELECT action, COUNT(*) AS n, SUM(1 - ok) AS errors "
            "FROM tool_calls GROUP BY action ORDER BY n DESC"
        ).fetchall()
        return {
            "runs": total,
            "rated": rated,
            "avg_rating": float(avg) if avg is not None else None,
            "tools": [
                {"action": r["action"], "calls": r["n"], "errors": r["errors"]}
                for r in tool_rows
            ],
        }

    # ------------------------------------------------------------------
    # Critiques + lessons (self-evolution)
    # ------------------------------------------------------------------
    def save_critique(self, run_id: int, *, overall_score: Optional[int],
                      issues: List[Dict[str, Any]],
                      raw: Dict[str, Any]) -> None:
        """Persist a Critic verdict for one run. Idempotent (PK = run_id)."""
        self._conn().execute(
            "INSERT OR REPLACE INTO critiques "
            "(run_id, overall_score, issues_json, raw_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (run_id,
             overall_score,
             json.dumps(issues, ensure_ascii=False, default=str)[:8000],
             json.dumps(raw, ensure_ascii=False, default=str)[:16000],
             _iso_now()),
        )

    def get_critique(self, run_id: int) -> Optional[Dict[str, Any]]:
        row = self._conn().execute(
            "SELECT * FROM critiques WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "overall_score": row["overall_score"],
            "issues": json.loads(row["issues_json"] or "[]"),
            "raw": json.loads(row["raw_json"] or "{}"),
            "created_at": row["created_at"],
        }

    def add_lessons(self, lessons: Iterable[Any], *,
                    source_run: Optional[int] = None) -> int:
        """Insert distilled lessons. Existing lessons get a +1 weight bump.

        Each lesson can be either:
          * a plain string (legacy) — stored under skill ``'synthesis'``;
          * a dict ``{"skill": ..., "text": ...}`` from the skill-aware
            :class:`russell.critic.LessonExtractor`.

        Returns the count of *new* lessons inserted.
        """
        from .skills import skill_for_category

        now = _iso_now()
        c = self._conn()
        added = 0
        for raw in lessons:
            if isinstance(raw, dict):
                text = (raw.get("text") or "").strip()
                skill = skill_for_category(str(raw.get("skill", "")))
            else:
                text = (raw or "").strip()
                skill = "synthesis"
            if not text or len(text) > 500:
                continue
            existing = c.execute(
                "SELECT id, weight FROM lessons WHERE text = ?", (text,)
            ).fetchone()
            if existing is None:
                c.execute(
                    "INSERT INTO lessons (text, skill, source_run, weight, created_at, last_seen) "
                    "VALUES (?, ?, ?, 1.0, ?, ?)",
                    (text, skill, source_run, now, now),
                )
                added += 1
            else:
                c.execute(
                    "UPDATE lessons SET weight = weight + 1.0, last_seen = ?, skill = ? "
                    "WHERE id = ?",
                    (now, skill, existing["id"]),
                )
        return added

    def record_skill_scores(self, run_id: int,
                            scores: Dict[str, int]) -> None:
        """Persist per-skill 1–10 scores from a critique.

        Used by ``--skill-stats`` to surface trends over time. Bad scores
        are NOT auto-acted-upon — lessons remain the only feedback channel.
        """
        if not scores:
            return
        from .skills import skill_for_category
        now = _iso_now()
        rows = [
            (run_id, skill_for_category(k), int(v), now)
            for k, v in scores.items()
            if isinstance(v, (int, float))
        ]
        self._conn().executemany(
            "INSERT INTO skill_scores (run_id, skill, score, recorded_at) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )

    def skill_stats(self, *, recent: int = 20) -> List[Dict[str, Any]]:
        """Per-skill aggregate stats over the most-recent runs.

        Returns one row per skill seen, sorted alphabetically:
        ``{skill, n, avg, min, max, last, trend}``. ``trend`` is the
        difference between the average of the most-recent half of the
        window and the older half (positive = improving).
        """
        c = self._conn()
        rows = c.execute(
            "SELECT skill, score, recorded_at FROM skill_scores "
            "ORDER BY id DESC LIMIT ?",
            (max(1, recent) * 16,),  # generous upper bound across skills
        ).fetchall()
        buckets: Dict[str, List[int]] = {}
        for r in rows:
            buckets.setdefault(r["skill"], []).append(int(r["score"]))
        out: List[Dict[str, Any]] = []
        for skill in sorted(buckets):
            xs = buckets[skill][:recent]  # most recent first
            if not xs:
                continue
            half = max(1, len(xs) // 2)
            recent_half = xs[:half]
            older_half = xs[half:] or recent_half
            trend = (sum(recent_half) / len(recent_half)) - \
                    (sum(older_half) / len(older_half))
            out.append({
                "skill": skill,
                "n":     len(xs),
                "avg":   round(sum(xs) / len(xs), 2),
                "min":   min(xs),
                "max":   max(xs),
                "last":  xs[0],
                "trend": round(trend, 2),
            })
        return out

    def top_lessons(self, k: int = 12,
                    skill: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return the highest-weighted lessons (most-reinforced first).

        When ``skill`` is given, results are filtered to that skill bucket.
        """
        if skill:
            rows = self._conn().execute(
                "SELECT id, text, skill, weight, source_run, last_seen "
                "FROM lessons WHERE skill = ? "
                "ORDER BY weight DESC, last_seen DESC LIMIT ?",
                (skill, k),
            ).fetchall()
        else:
            rows = self._conn().execute(
                "SELECT id, text, skill, weight, source_run, last_seen "
                "FROM lessons ORDER BY weight DESC, last_seen DESC LIMIT ?",
                (k,),
            ).fetchall()
        return [dict(r) for r in rows]

    def forget_lesson(self, lesson_id: int) -> bool:
        """Drop a lesson (e.g. user disagrees with it). Returns True if deleted."""
        cur = self._conn().execute(
            "DELETE FROM lessons WHERE id = ?", (lesson_id,)
        )
        return cur.rowcount > 0


    # ------------------------------------------------------------------
    # Few-shot rendering for prompt injection
    # ------------------------------------------------------------------
    def render_few_shot(self, topic: str, *, k_good: int = 2,
                        k_bad: int = 1, opening_chars: int = 280) -> str:
        """Format past experience as a compact prompt section.

        Returns the empty string when no useful memory exists, so the
        caller can unconditionally append.
        """
        candidates = self.similar(topic, k=k_good + k_bad + 4,
                                  require_finished=True)
        # Bucket: rated >= 4 = good, rated <= 2 = avoid. Unrated ignored.
        good = [r for r in candidates if r.rating is not None and r.rating >= 4]
        bad = [r for r in candidates if r.rating is not None and r.rating <= 2]
        good = good[:k_good]
        bad = bad[:k_bad]
        if not good and not bad:
            return ""

        lines: List[str] = ["## 过往经验 (memory recall)",
                            "下面是过去与本题相关、用户已评分过的写作样本。"
                            "请**借鉴高分样本的策略**，**避免重复低分样本中的问题**。"]
        if good:
            lines.append("\n### ✅ 高分样本（评分 ≥ 4）")
            for r in good:
                lines.append(self._format_sample(r, opening_chars, good=True))
        if bad:
            lines.append("\n### ⚠️ 低分样本（评分 ≤ 2，请规避）")
            for r in bad:
                lines.append(self._format_sample(r, opening_chars, good=False))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _row_to_pastrun(self, row: sqlite3.Row) -> PastRun:
        run_id = int(row["id"])
        tool_rows = self._conn().execute(
            "SELECT action, COUNT(*) AS n FROM tool_calls "
            "WHERE run_id = ? GROUP BY action",
            (run_id,),
        ).fetchall()
        return PastRun(
            id=run_id,
            topic=row["topic"],
            model=row["model"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            status=row["status"],
            article=row["article"],
            rating=row["rating"],
            notes=row["notes"],
            tool_summary={r["action"]: int(r["n"]) for r in tool_rows},
        )

    @staticmethod
    def _format_sample(r: PastRun, opening_chars: int, *, good: bool) -> str:
        opening = (r.article or "").strip().replace("\n", " ")
        if len(opening) > opening_chars:
            opening = opening[:opening_chars] + "…"
        notes = (r.notes or "").strip()
        marker = "★" * (r.rating or 0)
        bits = [
            f"- **{marker}** _topic_: {r.topic.strip()[:160]}",
            f"  _opening_: {opening or '(empty)'}",
        ]
        if notes:
            label = "lessons" if good else "reviewer flagged"
            bits.append(f"  _{label}_: {notes[:240]}")
        return "\n".join(bits)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())
