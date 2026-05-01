"""Russell — a self-evolving local-LLM writing agent.

Public API surface (everything else is implementation detail you can still
import, but may change between releases):

Agent
-----
* :class:`Russell`           — the ReAct loop. ``Russell().run(topic)``.
* :class:`AgentConfig`       — knobs: ``critic_revise``, ``library_dir``, …
* :class:`StepRecord`        — payload passed to ``on_step`` callbacks.

Memory
------
* :class:`ExperienceStore`   — SQLite-backed run / lesson / score store.

Self-evolution
--------------
* :class:`Critic`            — editorial review pass.
* :class:`Reviser`           — applies the critique to the article.
* :class:`LessonExtractor`   — distills generalisable craft rules.
* :class:`CritiqueReport`    — Critic's structured verdict.
* :func:`compile_overlay`    — render lessons → ``prompt.overlay.md``.

Skills
------
* :class:`Skill`             — one named competency.
* :data:`SKILLS`             — the canonical tuple of all skills.
* :data:`SKILL_IDS`          — convenience tuple of ids.
* :func:`find_skill`         — id lookup.
* :func:`render_skill_manifest` — Markdown block injected into the prompt.

Usage
-----
>>> from russell import Russell, AgentConfig
>>> agent = Russell(AgentConfig(critic_revise=True, distill_lessons=True))
>>> article = agent.run("Why local LLMs matter in 2026 — 1500 words.")

See the ``examples/`` directory for runnable scripts and ``docs/`` for the
full architecture, skill manifest, and self-evolution write-ups.
"""
from .agent import AgentConfig, Russell, StepRecord
from .critic import Critic, CritiqueReport, LessonExtractor, Reviser, compile_overlay
from .memory import ExperienceStore
from .skills import SKILLS, SKILL_IDS, Skill, find_skill, render_skill_manifest

__all__ = [
    # agent
    "Russell", "AgentConfig", "StepRecord",
    # memory
    "ExperienceStore",
    # self-evolution
    "Critic", "Reviser", "LessonExtractor", "CritiqueReport",
    "compile_overlay",
    # skills
    "Skill", "SKILLS", "SKILL_IDS", "find_skill", "render_skill_manifest",
]
__version__ = "0.4.0"
