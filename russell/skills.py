"""Russell's skill manifest and per-skill self-evolution glue.

Why a skills module?
--------------------
Russell exposes ~13 individual *tools* (search_web, read_pdf, cite, …),
but tools alone don't tell the agent — or the user — what Russell is
actually *good at*. Skills group tools and behaviour into named
competencies so that:

* The agent can describe its own capabilities to itself in the system
  prompt (less hallucination of nonexistent tools, more deliberate
  selection).
* The Critic can score the article *per skill* instead of via four
  generic axes, surfacing which competency needs work.
* Each lesson learned in :class:`russell.critic.LessonExtractor` is
  tagged with the skill it improves, so the prompt overlay can be
  organised by skill — making evolution legible.

This file is the single source of truth for the skill list. To add a
new skill: append a :class:`Skill` to ``SKILLS`` below and reference
its tool ids; it will automatically appear in the prompt manifest, the
critic's scoring categories, and the overlay.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple


__all__ = [
    "Skill", "SKILLS", "SKILL_IDS", "find_skill", "skill_for_category",
    "render_skill_manifest", "tools_for_skill",
]


@dataclass(frozen=True)
class Skill:
    """One named competency Russell tries to perform well at."""
    id: str
    """Stable machine identifier; used in DB rows and overlay sections."""
    name: str
    """Short human-friendly label."""
    description: str
    """What the skill *does* — shown in the system prompt manifest."""
    tools: Tuple[str, ...]
    """Tool ids (matching ``Tool.name`` in :mod:`russell.tools`) that this
    skill depends on. Informational only — nothing is auto-restricted."""
    success_criteria: Tuple[str, ...]
    """Concrete, observable signs the skill was applied well. Fed into the
    Critic so it knows what 'good' looks like for this skill."""
    failure_modes: Tuple[str, ...] = field(default_factory=tuple)
    """Common ways the skill goes wrong. Also fed into the Critic."""


# ---------------------------------------------------------------------------
# The canonical list of skills
# ---------------------------------------------------------------------------
SKILLS: Tuple[Skill, ...] = (
    Skill(
        id="research",
        name="Open-web research",
        description=(
            "Find authoritative sources on the open web, triangulate "
            "across them, and extract the specific facts the article "
            "needs. Good research is targeted, not exhaustive."
        ),
        tools=("search_web", "fetch_url"),
        success_criteria=(
            "Search queries are specific (named entities, dates, numbers).",
            "At least one primary source is fetched, not just summaries.",
            "Conflicting sources are reconciled or flagged.",
        ),
        failure_modes=(
            "Vague single-keyword searches that return generic SEO pages.",
            "Citing only the first result without cross-checking.",
            "Treating an LLM-generated snippet as a primary source.",
        ),
    ),
    Skill(
        id="academic_reading",
        name="Academic paper reading",
        description=(
            "Locate, download, and read scholarly papers — including "
            "skimming figures and tables — to ground claims in peer-"
            "reviewed work."
        ),
        tools=("search_academic", "arxiv_fetch", "read_pdf",
               "read_paper", "read_pdf_visual"),
        success_criteria=(
            "Paper choice matches the topic's depth (recency, venue).",
            "Specific page numbers / sections are referenced, not just titles.",
            "Visual content (figures, tables) is consulted when claims hinge on it.",
        ),
        failure_modes=(
            "Citing an arXiv title without reading the abstract.",
            "Quoting a paper's claim without checking whether it was retracted "
            "or contradicted by later work.",
        ),
    ),
    Skill(
        id="library",
        name="Local library reading",
        description=(
            "Search the user's local document library (PDFs and notes), "
            "then drill into the most relevant page ranges for context."
        ),
        tools=("local_kb_query", "list_library", "read_pdf"),
        success_criteria=(
            "User-supplied documents are checked before generic web search.",
            "The top hit is opened with `read_pdf` for the cited page range, "
            "not summarised from the snippet alone.",
        ),
        failure_modes=(
            "Ignoring the local library when one is configured.",
            "Treating snippet excerpts as the full context.",
        ),
    ),
    Skill(
        id="sourcing",
        name="Citation discipline",
        description=(
            "Attach a citation to every non-obvious factual claim, "
            "deduplicate sources, and use a consistent format throughout."
        ),
        tools=("cite",),
        success_criteria=(
            "Every quantitative claim has an inline citation in the same paragraph.",
            "Each citation resolves to a real, fetched URL or paper id.",
            "No duplicate sources under different shortlinks.",
        ),
        failure_modes=(
            "Hallucinated URLs or fabricated author names.",
            "Citing a source for a claim it doesn't actually make.",
            "Bare links without anchor text or context.",
        ),
    ),
    Skill(
        id="synthesis",
        name="Synthesis & structure",
        description=(
            "Turn raw evidence into an article with a clear thesis, "
            "logical section flow, and a memorable lead — not a list "
            "of bullet-pointed quotes."
        ),
        tools=("save_note", "read_note"),
        success_criteria=(
            "Lead opens with a concrete scene, number, or name.",
            "Each section advances the thesis; no orphan paragraphs.",
            "Transitions explain *why* the next idea follows.",
        ),
        failure_modes=(
            "Wikipedia-style 'history → applications → criticism' scaffolding.",
            "Burying the thesis after the third section.",
            "Concatenating quotes without analysis.",
        ),
    ),
    Skill(
        id="voice",
        name="Voice & prose craft",
        description=(
            "Write with a distinct, confident, human voice. Vary sentence "
            "length. Cut hedging and corporate filler."
        ),
        tools=(),
        success_criteria=(
            "Average sentence length varies; no run of identical openers.",
            "Concrete nouns and active verbs dominate.",
            "No 'in today's fast-paced world' or 'it is important to note'.",
        ),
        failure_modes=(
            "AI-tells: 'delve', 'in conclusion', 'tapestry of', etc.",
            "Repetitive sentence structures.",
            "Hedging every claim into meaninglessness.",
        ),
    ),
    Skill(
        id="accuracy",
        name="Factual accuracy",
        description=(
            "Verify that names, dates, numbers, and quotes match the "
            "underlying sources. Catch your own hallucinations before "
            "the user does."
        ),
        tools=("fetch_url", "read_pdf", "local_kb_query"),
        success_criteria=(
            "Every named entity, date, and number can be traced to a tool result.",
            "Direct quotes appear verbatim in the cited source.",
        ),
        failure_modes=(
            "Inventing plausible-sounding statistics.",
            "Misattributing a quote to the wrong author.",
            "Stating a date from training memory without verification.",
        ),
    ),
    Skill(
        id="tool_use",
        name="Tool selection & efficiency",
        description=(
            "Pick the smallest set of tool calls that gets the job done. "
            "Prefer the most specific tool (e.g. `read_pdf` over scraping "
            "an HTML preview) and stop when you have enough."
        ),
        tools=("python_exec",),
        success_criteria=(
            "No redundant duplicate searches.",
            "Errors are diagnosed and the approach changed, not retried.",
            "The agent stops calling tools once it has enough to write.",
        ),
        failure_modes=(
            "Looping on the same failing query.",
            "Using `search_web` when `search_academic` or `local_kb_query` fits.",
            "Continuing to gather material long past the point of diminishing returns.",
        ),
    ),
)

SKILL_IDS: Tuple[str, ...] = tuple(s.id for s in SKILLS)


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------
def find_skill(skill_id: str) -> Optional[Skill]:
    """Return the :class:`Skill` with the given id, or ``None``."""
    for s in SKILLS:
        if s.id == skill_id:
            return s
    return None


# Map legacy critic categories ('structure', 'evidence', …) onto skill ids.
# Used so older critique payloads still flow through the per-skill pipeline.
_CATEGORY_ALIASES = {
    "structure": "synthesis",
    "evidence":  "sourcing",
    "voice":     "voice",
    "accuracy":  "accuracy",
    "research":  "research",
    "sourcing":  "sourcing",
    "synthesis": "synthesis",
    "tool_use":  "tool_use",
    "tools":     "tool_use",
    "library":   "library",
    "academic":  "academic_reading",
    "academic_reading": "academic_reading",
    "other":     "synthesis",  # default bucket
}


def skill_for_category(category: str) -> str:
    """Resolve a critic ``issues[].category`` value to a canonical skill id.

    Unknown categories fall back to ``synthesis`` so the lesson is never
    dropped silently.
    """
    if not category:
        return "synthesis"
    return _CATEGORY_ALIASES.get(category.strip().lower(), "synthesis")


def tools_for_skill(skill_id: str) -> Tuple[str, ...]:
    s = find_skill(skill_id)
    return s.tools if s else ()


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------
def render_skill_manifest(*, include_criteria: bool = True) -> str:
    """Render the skill list as a Markdown section for the system prompt.

    Kept compact — one bullet per skill, criteria as a sub-list — to avoid
    bloating the prompt while still giving the model a checklist to apply.
    """
    lines: List[str] = ["## Your skills",
                        "You are evaluated on these named competencies. "
                        "Use the matching tools deliberately:\n"]
    for s in SKILLS:
        tools = ", ".join(f"`{t}`" for t in s.tools) if s.tools else "_(no tools)_"
        lines.append(f"- **{s.name}** (`{s.id}`) — {s.description}")
        lines.append(f"  - Tools: {tools}")
        if include_criteria and s.success_criteria:
            lines.append("  - Do: " + "; ".join(s.success_criteria))
        if include_criteria and s.failure_modes:
            lines.append("  - Avoid: " + "; ".join(s.failure_modes))
    return "\n".join(lines) + "\n"


def render_critic_skill_rubric() -> str:
    """A short version of the manifest, designed for the Critic's prompt.

    The Critic uses this to score each skill on 1–10 and tag every issue
    with a skill id from :data:`SKILL_IDS`.
    """
    bits: List[str] = []
    for s in SKILLS:
        bits.append(f"- `{s.id}` ({s.name}): {s.description}")
    return "Skill rubric (use these ids in `category` and `scores`):\n" + \
           "\n".join(bits)
