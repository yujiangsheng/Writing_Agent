"""Self-evolution: Critic, Reviser, LessonExtractor, and prompt overlay.

The agent's autonomy is bounded — every artefact in this module ultimately
either ends up on disk (overlay file) or in the SQLite ``lessons`` table,
both of which the user can inspect, edit, or delete. There is no silent
self-modification.

Pipeline
--------

After Russell emits ``"action": "final"``, if ``AgentConfig.critic_revise``
is true, the agent runs:

1. :class:`Critic`        — a separate LLM pass scores the article on
   structure, evidence, voice, accuracy and surfaces concrete issues as
   strict JSON.
2. :class:`Reviser`       — a second LLM pass takes the critique and
   produces an improved article. The revised version is what's returned to
   the user.
3. :class:`LessonExtractor` — distills the critique into reusable
   *generalisable* lessons (not topic-specific facts) and stores them
   in the experience DB. These lessons feed back into the system prompt
   on subsequent runs via :func:`compile_overlay`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from .util import extract_json
from .skills import (SKILL_IDS, render_critic_skill_rubric, skill_for_category,
                     find_skill)

if TYPE_CHECKING:  # pragma: no cover
    from .llm import OllamaClient
    from .memory import ExperienceStore


__all__ = [
    "CritiqueReport", "Critic", "Reviser", "LessonExtractor",
    "compile_overlay", "DEFAULT_OVERLAY_PATH",
]


DEFAULT_OVERLAY_PATH = Path(__file__).resolve().parent.parent / "prompt.overlay.md"


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------
_CRITIC_SYSTEM_TEMPLATE = """\
You are a meticulous senior editor reviewing a Markdown article written
by an AI writing agent. Your job is to identify *concrete, fixable*
problems and propose specific revisions — not to praise.

{SKILL_RUBRIC}

Reply with EXACTLY one JSON object on the first line of your reply,
nothing else, with this shape:

{{
  "overall_score": <int 1..10>,
  "scores": {{
    "<skill_id>": <1..10>, ...      // one entry per skill above
  }},
  "issues": [
    {{
      "category": "<skill_id>",     // MUST be one of the skill ids
      "severity": "low|medium|high",
      "where":    "<short locator, e.g. 'lead paragraph' or 'section 3'>",
      "problem":  "<what is wrong>",
      "fix":      "<concrete suggested rewrite or addition>"
    }}
  ],
  "summary": "<one-paragraph editorial verdict>"
}}

Be ruthless about specificity. Generic complaints like 'needs more depth'
are worthless — name the exact paragraph and propose the exact fix.
"""


def _critic_system() -> str:
    return _CRITIC_SYSTEM_TEMPLATE.replace(
        "{SKILL_RUBRIC}", render_critic_skill_rubric())


@dataclass
class CritiqueReport:
    """Structured critic output."""
    overall_score: Optional[int]
    scores: Dict[str, int] = field(default_factory=dict)
    issues: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_high_severity(self) -> bool:
        return any(i.get("severity") == "high" for i in self.issues)

    @classmethod
    def parse(cls, raw_text: str) -> "CritiqueReport":
        decoded = extract_json(raw_text) or {}
        return cls(
            overall_score=_safe_int(decoded.get("overall_score")),
            scores={k: _safe_int(v) for k, v in (decoded.get("scores") or {}).items()
                    if _safe_int(v) is not None},
            issues=list(decoded.get("issues") or []),
            summary=str(decoded.get("summary", ""))[:2000],
            raw=decoded,
        )


class Critic:
    """LLM-driven editorial review pass."""

    def __init__(self, llm: "OllamaClient") -> None:
        self.llm = llm

    def review(self, topic: str, article: str) -> CritiqueReport:
        if not article.strip():
            return CritiqueReport(overall_score=None,
                                  summary="empty article")
        user = (
            f"Original brief / topic:\n{topic.strip()}\n\n"
            f"Article to review (Markdown):\n---\n{article.strip()[:16000]}\n---"
        )
        raw = self.llm.chat([
            {"role": "system", "content": _critic_system()},
            {"role": "user", "content": user},
        ])
        report = CritiqueReport.parse(raw)
        # Normalise legacy / freeform category names onto canonical skill ids.
        for issue in report.issues:
            issue["category"] = skill_for_category(issue.get("category", ""))
        report.scores = {
            skill_for_category(k): v for k, v in report.scores.items()
        }
        return report


# ---------------------------------------------------------------------------
# Reviser
# ---------------------------------------------------------------------------
_REVISER_SYSTEM = """\
You are the original author of the article below. A senior editor has
returned it with concrete issues. Produce a REVISED version of the
full article that:

  - addresses every high- and medium-severity issue,
  - keeps the parts the editor did not flag,
  - preserves voice, citations, and structure unless asked to change.

Reply with the FULL revised Markdown article only. Do not include any
preface, JSON, commentary, or change-log — just the article.
"""


class Reviser:
    """LLM-driven revision pass that consumes a :class:`CritiqueReport`."""

    def __init__(self, llm: "OllamaClient") -> None:
        self.llm = llm

    def revise(self, topic: str, article: str,
               critique: CritiqueReport) -> str:
        if not critique.issues:
            return article  # nothing to do
        issues_dump = "\n".join(
            f"- [{i.get('severity', '?')}] {i.get('category', '?')} "
            f"@ {i.get('where', '?')}: {i.get('problem', '')} "
            f"\u2192 fix: {i.get('fix', '')}"
            for i in critique.issues[:20]
        )
        user = (
            f"Topic:\n{topic.strip()}\n\n"
            f"Editor's verdict:\n{critique.summary}\n\n"
            f"Issues to address:\n{issues_dump}\n\n"
            f"Original article:\n---\n{article.strip()[:16000]}\n---"
        )
        return self.llm.chat([
            {"role": "system", "content": _REVISER_SYSTEM},
            {"role": "user", "content": user},
        ]).strip()


# ---------------------------------------------------------------------------
# LessonExtractor
# ---------------------------------------------------------------------------
_LESSON_SYSTEM = """\
You convert one editorial critique into a list of short, *generalisable*
writing lessons that apply to FUTURE articles on different topics.

Strict rules:
  - Output ONLY a JSON array on the first line. No prose.
  - Each item is an object: {"skill": "<skill_id>", "text": "<lesson>"}.
  - `skill` MUST be one of the provided skill ids.
  - `text` is one sentence, imperative voice, <= 25 words.
  - Lessons MUST be topic-agnostic. NEVER mention the specific subject
    of the article (no "LLM", "sourdough", "Series-B startups", etc.).
  - Prefer process / craft lessons ("ground every claim in a number"),
    avoid restating issues ("the lead was vague").
  - 0 to 5 lessons total. Quality over quantity. Empty array is OK.

Example good output:
  [{"skill": "synthesis",
    "text": "Open with a concrete number, name, or scene before any abstraction."},
   {"skill": "sourcing",
    "text": "Every quantitative claim needs an inline citation in the same paragraph."}]
"""


def _lesson_user(critique: CritiqueReport) -> str:
    skill_ids = ", ".join(SKILL_IDS)
    body = (
        f"Allowed skill ids: {skill_ids}\n\n"
        "Editor's summary:\n" + (critique.summary or "(none)") + "\n\n"
        "Issues:\n" + "\n".join(
            f"- [{i.get('severity', '?')}] {i.get('category', '?')}: "
            f"{i.get('problem', '')} \u2192 {i.get('fix', '')}"
            for i in critique.issues[:20]
        )
    )
    return body


class LessonExtractor:
    """Distills a critique into generalisable rules for future runs."""

    def __init__(self, llm: "OllamaClient") -> None:
        self.llm = llm

    def distill(self, critique: CritiqueReport) -> List[Dict[str, str]]:
        """Return a list of ``{"skill": ..., "text": ...}`` dicts.

        Older callers can iterate ``[d['text'] for d in result]`` to keep
        the previous string-list contract.
        """
        if not critique.issues:
            return []
        raw = self.llm.chat([
            {"role": "system", "content": _LESSON_SYSTEM},
            {"role": "user", "content": _lesson_user(critique)},
        ])
        return _parse_lesson_list(raw)


# ---------------------------------------------------------------------------
# Prompt overlay compilation
# ---------------------------------------------------------------------------
_OVERLAY_HEADER = """\
<!--
  This file is auto-generated by Russell from accumulated `lessons` in the
  experience store. Russell will overwrite it each time the overlay is
  recompiled. To pin or remove a specific lesson, edit it directly in the
  database (`russell --forget-lesson ID`) — manual edits to this file are
  preserved between runs but lost on recompilation.

  To disable overlay injection entirely, delete this file or pass
  `AgentConfig(prompt_overlay_path=None)`.
-->

## Internalised craft rules

The following rules were distilled from past editorial reviews. Apply them
to every article you produce, in addition to the workflow above.

"""


def compile_overlay(memory: "ExperienceStore", *, k: int = 12,
                    path: Optional[Path] = None) -> Path:
    """Render the top-k lessons into ``prompt.overlay.md`` on disk.

    Lessons are grouped by skill so the agent (and the user reading the
    file) can see *which competency* each rule is meant to improve.

    Returns the path written. Creates parent directories as needed.
    Overlay is *additive* to ``prompt.md`` \u2014 see :class:`russell.agent.Russell`.
    """
    target = Path(path or DEFAULT_OVERLAY_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    lessons = memory.top_lessons(k=k)
    if not lessons:
        body = _OVERLAY_HEADER + "_(no lessons learned yet)_\n"
        target.write_text(body, encoding="utf-8")
        return target

    # Bucket lessons by skill, preserving the (weight DESC) order inside.
    by_skill: Dict[str, List[Dict[str, Any]]] = {}
    for l in lessons:
        by_skill.setdefault(l.get("skill") or "synthesis", []).append(l)

    # Render skills in the canonical SKILL_IDS order, unknowns last.
    sections: List[str] = []
    seen = set()
    for sid in SKILL_IDS:
        if sid not in by_skill:
            continue
        skill = find_skill(sid)
        title = skill.name if skill else sid
        bullets = "\n".join(
            f"- {l['text']}  _(reinforced \u00d7{int(l['weight'])})_"
            for l in by_skill[sid]
        )
        sections.append(f"### {title}\n{bullets}")
        seen.add(sid)
    for sid, items in by_skill.items():
        if sid in seen:
            continue
        bullets = "\n".join(
            f"- {l['text']}  _(reinforced \u00d7{int(l['weight'])})_"
            for l in items
        )
        sections.append(f"### {sid}\n{bullets}")

    body = _OVERLAY_HEADER + "\n\n".join(sections) + "\n"
    target.write_text(body, encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _parse_lesson_list(raw: str) -> List[str]:
    """Parse a JSON array of strings; tolerant of fences/prose wrappers."""
    import json
    text = raw.strip()
    if text.startswith("```"):
        nl = text.find("\n")
        if nl != -1:
            text = text[nl + 1:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    # Try whole text first.
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Scan for the first balanced [...] block.
        depth = 0
        start = -1
        in_str = False
        esc = False
        data = None
        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "[":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0 and start >= 0:
                    try:
                        data = json.loads(text[start:i + 1])
                        break
                    except json.JSONDecodeError:
                        start = -1
        if data is None:
            return []
    if not isinstance(data, list):
        return []
    out: List[Dict[str, str]] = []
    for item in data:
        # New format: {"skill": ..., "text": ...}
        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
            skill = skill_for_category(str(item.get("skill", "")))
            if 5 <= len(text) <= 500:
                out.append({"skill": skill, "text": text})
        # Legacy format: bare string  →  default skill bucket
        elif isinstance(item, str):
            s = item.strip()
            if 5 <= len(s) <= 500:
                out.append({"skill": "synthesis", "text": s})
    return out
