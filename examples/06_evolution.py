"""Demo of Russell's self-evolution loop (no live LLM required).

Walks through every moving part of the evolution pipeline using a tiny
fake LLM, so the example is fully reproducible offline:

  1. Critic reviews an article  → CritiqueReport
  2. Reviser produces an improved article from the critique
  3. LessonExtractor distills generalisable craft rules
  4. Lessons are stored in the experience DB (deduped, weighted)
  5. compile_overlay() renders ``prompt.overlay.md`` from the top lessons
  6. A fresh Russell instance auto-injects the overlay into its system prompt

Run::

    python examples/06_evolution.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from russell import Critic, ExperienceStore, LessonExtractor, Reviser, compile_overlay


# A trivially scriptable LLM stand-in -----------------------------------------
class FakeLLM:
    def __init__(self, responses):
        self._responses = list(responses)

    def chat(self, messages, stop=None):
        return self._responses.pop(0)


CRITIQUE_JSON = json.dumps({
    "overall_score": 5,
    "scores": {"structure": 6, "evidence": 4, "voice": 5, "accuracy": 6},
    "issues": [
        {"category": "voice", "severity": "high", "where": "lead",
         "problem": "opens with abstraction, no concrete hook",
         "fix": "lead with a specific number or scene"},
        {"category": "evidence", "severity": "medium", "where": "section 2",
         "problem": "claim about adoption has no source",
         "fix": "cite a primary survey or report inline"},
    ],
    "summary": "Solid skeleton, weak lead and unsourced quantitative claim.",
})

REVISED_ARTICLE = (
    "# Revised draft\n\nIn 2023, 38% of Fortune-500 CIOs reported "
    "deploying at least one in-house AI agent (McKinsey, 2024)..."
)

LESSONS_JSON = json.dumps([
    "Open with a concrete number, name, or scene before any abstraction.",
    "Pair every quantitative claim with an inline citation in the same paragraph.",
])


def main() -> None:
    article = (
        "# AI agents in the enterprise\n\n"
        "AI agents are transforming how companies work. They handle tasks, "
        "automate workflows, and unlock productivity..."
    )
    topic = "Write a 600-word essay on AI agents in the enterprise."

    print("=" * 72)
    print("Step 1/5  Critic reviews the draft")
    print("=" * 72)
    critic = Critic(FakeLLM([CRITIQUE_JSON]))
    critique = critic.review(topic, article)
    print(f"  overall_score = {critique.overall_score}")
    print(f"  scores        = {critique.scores}")
    print(f"  issues        = {len(critique.issues)} "
          f"(high severity: {critique.has_high_severity})")
    print(f"  summary       = {critique.summary}\n")

    print("=" * 72)
    print("Step 2/5  Reviser produces an improved article")
    print("=" * 72)
    reviser = Reviser(FakeLLM([REVISED_ARTICLE]))
    revised = reviser.revise(topic, article, critique)
    print(revised[:200] + ("..." if len(revised) > 200 else "") + "\n")

    print("=" * 72)
    print("Step 3/5  LessonExtractor distills generalisable rules")
    print("=" * 72)
    distiller = LessonExtractor(FakeLLM([LESSONS_JSON]))
    lessons = distiller.distill(critique)
    for l in lessons:
        print(f"  - {l}")
    print()

    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "russell.db"
        overlay_path = Path(td) / "prompt.overlay.md"

        print("=" * 72)
        print("Step 4/5  Persist lessons to the experience store")
        print("=" * 72)
        with ExperienceStore(db_path) as mem:
            run_id = mem.start_run(topic, model="fake")
            mem.finish_run(run_id, status="done", article=revised)
            mem.save_critique(run_id, overall_score=critique.overall_score,
                              issues=critique.issues, raw=critique.raw)
            n1 = mem.add_lessons(lessons, source_run=run_id)
            print(f"  added {n1} new lesson(s)")
            # Re-add to demonstrate dedupe + weight bump
            n2 = mem.add_lessons(lessons[:1], source_run=run_id)
            print(f"  re-adding the first lesson \u2192 {n2} new "
                  f"(weight bumped instead)")
            top = mem.top_lessons(k=10)
            for l in top:
                print(f"    #{l['id']}  \u00d7{int(l['weight'])}  {l['text']}")
            print()

            print("=" * 72)
            print("Step 5/5  Compile prompt overlay")
            print("=" * 72)
            path = compile_overlay(mem, path=overlay_path)
            print(f"  wrote \u2192 {path}\n")
            print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
