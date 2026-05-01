"""Russell — the ReAct agent loop.

Russell loads ``prompt.md`` as its system prompt, then drives a
Thought / Action / Observation loop using a JSON-action protocol that's robust
across local LLMs (qwen3, llama3, deepseek-r1, …). When the model emits a
``final`` action, the loop stops and the article body is returned.

Public surface
--------------
* :class:`AgentConfig` — runtime knobs (max steps, output dir, prompt path).
* :class:`StepRecord`  — per-step audit record exposed via ``on_step``.
* :class:`Russell`     — the agent itself; call :meth:`Russell.run`.

Cancellation
------------
Pass a :class:`threading.Event` (or call :meth:`Russell.cancel`) to abort
between ReAct steps. The agent checks the event before every LLM call and
before processing each observation, so cancellation is bounded to one in-flight
step.

Example
-------
::

    from russell import Russell
    article = Russell().run("写一篇 RAG 与长上下文模型取舍的专题文章")
    print(article)
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .critic import (
    Critic, CritiqueReport, LessonExtractor, Reviser,
    DEFAULT_OVERLAY_PATH, compile_overlay,
)
from .llm import LLMConfig, OllamaClient
from .memory import ExperienceStore
from .tools import Scratchpad, ToolRegistry, build_default_registry
from .util import extract_json, truncate_for_log


__all__ = ["AgentConfig", "StepRecord", "Russell", "REPO_ROOT", "DEFAULT_PROMPT_PATH"]


# ---------------------------------------------------------------------------
# Paths & prompt scaffolding
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_PATH = REPO_ROOT / "prompt.md"


REACT_PROTOCOL = """
=== ReAct Protocol (machine-enforced) ===

You MUST reply at every turn with a single JSON object on the FIRST line of
your message, and nothing else before it. Two shapes are allowed:

(1) Tool call:
{"thought": "<short reasoning>", "action": "<tool_name>", "args": { ... }}

(2) Final answer (article delivered to user):
{"thought": "<short reasoning>", "action": "final", "content": "<full markdown article>"}

Rules:
- `action` must be one of the registered tools, or the literal string "final".
- `args` must match the tool's signature; pass keyword arguments only.
- Do NOT wrap the JSON in markdown fences. Do NOT emit prose around it.
- After the JSON object you may optionally add a short explanation, but only the
  JSON object is parsed.
- When you are confident the article is complete and self-audited, emit the
  `final` action with the full markdown body in `content`.

Available tools:
{TOOL_MANIFEST}
""".strip()


_REPROMPT_BAD_JSON = (
    "Your previous reply did not contain a parseable JSON action. "
    "Reply with EXACTLY one JSON object as specified by the ReAct "
    "Protocol — nothing else."
)
_CANCEL_MESSAGE = "> ⛔ Russell run cancelled by user."


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class AgentConfig:
    """Runtime configuration for :class:`Russell`."""
    max_steps: int = 24
    verbose: bool = False
    output_dir: Optional[str] = None
    prompt_path: Optional[str] = None
    llm: LLMConfig = field(default_factory=LLMConfig)
    # --- self-evolution knobs (all opt-in) ---
    critic_revise: bool = False
    """If True, run a Critic→Reviser pass after the agent emits `final`. The
    revised article is what the user receives; the critique is stored."""
    distill_lessons: bool = False
    """If True (and critic_revise is on), extract generalisable craft lessons
    from the critique and persist them to the experience store."""
    auto_compile_overlay: bool = False
    """If True, recompile ``prompt.overlay.md`` from top lessons after each run."""
    prompt_overlay_path: Optional[str] = None
    """Path to the overlay file appended to ``prompt.md`` at run start.
    Defaults to ``<repo>/prompt.overlay.md``. Pass empty string to disable."""
    vision_model: Optional[str] = None
    """Default Ollama vision model for the ``read_pdf_visual`` tool
    (e.g. ``"qwen2.5vl:7b"``, ``"llava:13b"``). Falls back to
    ``$RUSSELL_VISION_MODEL`` then ``"llava"``."""
    library_dir: Optional[str] = None
    """Local document library root (PDFs + notes). Falls back to
    ``$RUSSELL_LIBRARY_DIR``. When set, ``local_kb_query`` and
    ``list_library`` search this directory."""


@dataclass
class StepRecord:
    """A single ReAct step, surfaced to ``on_step`` callbacks."""
    step: int
    thought: str
    action: str
    args: Dict[str, Any]
    observation: Any


# ---------------------------------------------------------------------------
# Russell
# ---------------------------------------------------------------------------
class Russell:
    """Expert-level writing agent.

    Parameters
    ----------
    config         : runtime config (defaults to a fresh :class:`AgentConfig`).
    tool_registry  : override the default tool set.
    llm_client     : inject your own LLM client (must expose ``ensure_model``
                     and ``chat(messages)``).
    on_step        : optional callback receiving each :class:`StepRecord`.
                     Useful for streaming progress to a UI.
    cancel_event   : a :class:`threading.Event`; setting it aborts the run at
                     the next safe boundary.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        tool_registry: Optional[ToolRegistry] = None,
        llm_client: Optional[OllamaClient] = None,
        on_step: Optional[Callable[[StepRecord], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        memory: Optional[ExperienceStore] = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.scratch = Scratchpad()
        self.llm = llm_client or OllamaClient(self.config.llm)
        self.tools = tool_registry or build_default_registry(
            self.scratch,
            llm=self.llm,
            vision_model=self.config.vision_model,
            library_dir=self.config.library_dir,
        )
        self.on_step = on_step
        self.cancel_event = cancel_event or threading.Event()
        self.memory = memory
        self.history: List[StepRecord] = []
        # The current run's id in the experience store, populated by ``run``.
        self.run_id: Optional[int] = None
        # Verify prompt.md exists up-front so we fail fast at construction.
        self._verify_prompt_path()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def cancel(self) -> None:
        """Request cooperative cancellation; observed between ReAct steps."""
        self.cancel_event.set()

    def run(self, topic: str) -> str:
        """Drive the ReAct loop until the model emits ``"action": "final"``.

        Returns the markdown article body. If the model exhausts the step
        budget, returns a warning prefix followed by the last raw model output.
        If cancellation is requested, returns :data:`_CANCEL_MESSAGE`.

        When an :class:`~russell.memory.ExperienceStore` is attached, the run
        is recorded (topic, model, every tool call, final article, status) so
        the user can rate it later and so future runs can recall it.
        """
        self._announce_model_resolution()
        self._open_memory_run(topic)

        system_prompt = self._compose_system_prompt(topic)
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": topic},
        ]
        last_raw = ""

        try:
            for step in range(1, self.config.max_steps + 1):
                if self.cancel_event.is_set():
                    self._close_memory_run("cancelled", _CANCEL_MESSAGE)
                    return _CANCEL_MESSAGE

                raw = self.llm.chat(messages)
                last_raw = raw
                if self.cancel_event.is_set():
                    self._close_memory_run("cancelled", _CANCEL_MESSAGE)
                    return _CANCEL_MESSAGE

                decision = extract_json(raw)
                if decision is None:
                    # One reprompt; the next step retries.
                    messages.append({"role": "assistant", "content": raw})
                    messages.append({"role": "user", "content": _REPROMPT_BAD_JSON})
                    continue

                thought = str(decision.get("thought", ""))
                action = str(decision.get("action", "")).strip()
                args = decision.get("args") or {}

                if action == "final":
                    content = decision.get("content", "")
                    self._emit(StepRecord(step, thought, action, {}, "<final delivered>"))
                    final_article = self._maybe_run_critic_revise(topic, content)
                    self._maybe_save_output(topic, final_article)
                    self._close_memory_run("done", final_article)
                    self._maybe_compile_overlay()
                    return final_article

                observation = self._dispatch(action, args)
                record = StepRecord(step, thought, action, args, observation)
                self.history.append(record)
                self._record_memory_step(record)
                self._emit(record)

                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": "Observation:\n" + json.dumps(
                        observation, ensure_ascii=False, default=str
                    )[:8000],
                })

            warning = self._format_step_budget_exhausted(last_raw)
            self._close_memory_run("exhausted", warning)
            return warning
        except Exception:
            self._close_memory_run("error", last_raw)
            raise

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _dispatch(self, action: str, args: Any) -> Any:
        """Look up an action and call it, normalising error shapes."""
        if not isinstance(args, dict):
            return {"error": "`args` must be a JSON object"}
        if self.tools.get(action) is None:
            return {
                "error": f"unknown action: {action!r}",
                "available": self.tools.names() + ["final"],
            }
        return self.tools.call(action, args)

    # -- memory plumbing ----------------------------------------------
    def _open_memory_run(self, topic: str) -> None:
        if self.memory is None:
            return
        try:
            self.run_id = self.memory.start_run(topic, self.llm.config.model)
        except Exception:  # noqa: BLE001 — memory failures must not abort run
            self.run_id = None

    def _record_memory_step(self, record: StepRecord) -> None:
        if self.memory is None or self.run_id is None:
            return
        try:
            self.memory.record_step(
                self.run_id, record.step, record.action,
                record.args, record.observation,
            )
        except Exception:  # noqa: BLE001
            pass

    def _close_memory_run(self, status: str, article: Optional[str]) -> None:
        if self.memory is None or self.run_id is None:
            return
        try:
            self.memory.finish_run(self.run_id, status=status, article=article)
        except Exception:  # noqa: BLE001
            pass

    def _compose_system_prompt(self, topic: str) -> str:
        """Base prompt + (optional) few-shot section recalled from memory.

        Re-rendered on every ``run()`` so live tool stats, a freshly
        recompiled prompt overlay, and topic-specific memory recall all take
        effect.
        """
        base = self._load_system_prompt()
        if self.memory is None:
            return base
        try:
            recall = self.memory.render_few_shot(topic)
        except Exception:  # noqa: BLE001
            recall = ""
        if not recall:
            return base
        return f"{base}\n\n---\n\n{recall}\n"

    def _announce_model_resolution(self) -> None:
        """Resolve model up front so the UI/event stream sees the real name."""
        try:
            self.llm.ensure_model()
        except Exception:  # noqa: BLE001 — actual failure surfaces in chat()
            return
        if self.on_step is not None and self.llm.resolution_reason:
            self.on_step(StepRecord(
                step=0,
                thought=self.llm.resolution_reason,
                action="model.resolve",
                args={"model": self.llm.config.model},
                observation="ok",
            ))

    def _verify_prompt_path(self) -> None:
        path = Path(self.config.prompt_path or DEFAULT_PROMPT_PATH)
        if not path.exists():
            raise FileNotFoundError(
                f"prompt.md not found at {path}. Set AgentConfig.prompt_path."
            )

    def _load_system_prompt(self) -> str:
        path = Path(self.config.prompt_path or DEFAULT_PROMPT_PATH)
        if not path.exists():
            raise FileNotFoundError(
                f"prompt.md not found at {path}. Set AgentConfig.prompt_path."
            )
        base = path.read_text(encoding="utf-8")
        # Skill manifest — keeps the model honest about what it can do
        # and gives the Critic a shared rubric. Single source of truth
        # is :mod:`russell.skills`.
        from .skills import render_skill_manifest
        skills_md = render_skill_manifest()
        overlay = self._load_overlay_text()
        if overlay:
            base = f"{base}\n\n---\n\n{skills_md}\n---\n\n{overlay}\n"
        else:
            base = f"{base}\n\n---\n\n{skills_md}"
        protocol = REACT_PROTOCOL.replace("{TOOL_MANIFEST}", self.tools.manifest())
        return f"{base}\n\n---\n\n{protocol}\n"

    def _load_overlay_text(self) -> str:
        """Read ``prompt.overlay.md`` if present and not explicitly disabled."""
        raw = self.config.prompt_overlay_path
        if raw == "":  # explicit opt-out
            return ""
        path = Path(raw) if raw else DEFAULT_OVERLAY_PATH
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def _maybe_run_critic_revise(self, topic: str, article: str) -> str:
        """Run Critic + Reviser pass; persist critique + lessons. Returns the
        article the user should receive (revised when applicable)."""
        if not self.config.critic_revise or not article.strip():
            return article
        try:
            critique = Critic(self.llm).review(topic, article)
        except Exception:  # noqa: BLE001
            return article
        self._emit(StepRecord(
            step=len(self.history) + 1,
            thought=critique.summary[:300],
            action="critic.review",
            args={"overall_score": critique.overall_score,
                  "issues": len(critique.issues)},
            observation=critique.scores or {},
        ))
        if self.memory is not None and self.run_id is not None:
            try:
                self.memory.save_critique(
                    self.run_id,
                    overall_score=critique.overall_score,
                    issues=critique.issues,
                    raw=critique.raw,
                )
                # Per-skill scores feed `--skill-stats` so the user (and
                # future Russell logic) can see which skills are improving.
                self.memory.record_skill_scores(self.run_id, critique.scores)
            except Exception:  # noqa: BLE001
                pass

        revised = article
        if critique.issues:
            try:
                revised = Reviser(self.llm).revise(topic, article, critique) or article
                self._emit(StepRecord(
                    step=len(self.history) + 2,
                    thought="applied editorial revisions",
                    action="reviser.revise",
                    args={"issues_addressed": len(critique.issues)},
                    observation=f"{len(revised)} chars",
                ))
            except Exception:  # noqa: BLE001
                revised = article

        if (self.config.distill_lessons
                and self.memory is not None
                and critique.issues):
            try:
                lessons = LessonExtractor(self.llm).distill(critique)
                if lessons:
                    n_new = self.memory.add_lessons(lessons, source_run=self.run_id)
                    self._emit(StepRecord(
                        step=len(self.history) + 3,
                        thought=f"distilled {len(lessons)} craft lessons",
                        action="lessons.distill",
                        args={"new": n_new, "total": len(lessons)},
                        observation=lessons,
                    ))
            except Exception:  # noqa: BLE001
                pass

        return revised

    def _maybe_compile_overlay(self) -> None:
        """Recompile prompt.overlay.md from the top-weighted lessons."""
        if (not self.config.auto_compile_overlay
                or self.memory is None
                or self.config.prompt_overlay_path == ""):
            return
        target = Path(self.config.prompt_overlay_path) if self.config.prompt_overlay_path \
            else None
        try:
            compile_overlay(self.memory, path=target)
        except Exception:  # noqa: BLE001
            pass

    def _emit(self, record: StepRecord) -> None:
        if self.on_step is not None:
            self.on_step(record)
        if self.config.verbose:
            print(
                f"[step {record.step:02d}] {record.action}  "
                f"args={truncate_for_log(record.args, 200)}  "
                f"obs={truncate_for_log(record.observation, 300)}"
            )

    def _maybe_save_output(self, topic: str, content: str) -> None:
        if not self.config.output_dir:
            return
        os.makedirs(self.config.output_dir, exist_ok=True)
        # Slug: keep word chars + CJK ideographs; collapse runs to "_".
        slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", topic).strip("_")[:60] or "article"
        path = os.path.join(self.config.output_dir, f"{slug}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        if self.config.verbose:
            print(f"[russell] article saved → {path}")

    def _format_step_budget_exhausted(self, last_raw: str) -> str:
        return (
            "> ⚠️ Russell exhausted its step budget without emitting a `final` "
            f"action ({self.config.max_steps} steps). Last raw model output:\n\n"
            + last_raw
        )
