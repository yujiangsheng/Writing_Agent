"""Tests for the skill manifest and per-skill self-evolution glue."""
from __future__ import annotations

from russell.critic import (CritiqueReport, LessonExtractor, compile_overlay)
from russell.memory import ExperienceStore
from russell.skills import (SKILLS, SKILL_IDS, find_skill, skill_for_category,
                            render_critic_skill_rubric, render_skill_manifest)


# A trivial stub so we don't need Ollama for these tests.
class StubLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0) if self.replies else ""


# ---------------------------------------------------------------------------
# Manifest basics
# ---------------------------------------------------------------------------
def test_skill_manifest_has_required_skills():
    expected = {"research", "academic_reading", "library", "sourcing",
                "synthesis", "voice", "accuracy", "tool_use"}
    assert expected.issubset(set(SKILL_IDS))


def test_find_skill_known_and_unknown():
    assert find_skill("voice").name.lower().startswith("voice")
    assert find_skill("does_not_exist") is None


def test_skill_for_category_aliases():
    # Legacy critic category names map onto canonical ids.
    assert skill_for_category("structure") == "synthesis"
    assert skill_for_category("evidence")  == "sourcing"
    assert skill_for_category("voice")     == "voice"
    assert skill_for_category("accuracy")  == "accuracy"
    # Unknown falls back, never drops.
    assert skill_for_category("xyz") == "synthesis"
    assert skill_for_category("")   == "synthesis"


def test_render_skill_manifest_mentions_every_skill():
    md = render_skill_manifest()
    for s in SKILLS:
        assert s.name in md
        assert f"`{s.id}`" in md


def test_render_critic_rubric_lists_skill_ids():
    rubric = render_critic_skill_rubric()
    for sid in SKILL_IDS:
        assert sid in rubric


# ---------------------------------------------------------------------------
# LessonExtractor distills skill-tagged dicts
# ---------------------------------------------------------------------------
def test_lesson_extractor_normalises_unknown_skill():
    # Model invents a skill name → must be coerced to a canonical id.
    llm = StubLLM([
        '[{"skill": "made_up", "text": "Always preview figures before quoting."}]'
    ])
    crit = CritiqueReport(
        overall_score=4,
        issues=[{"category": "accuracy", "severity": "high"}],
    )
    out = LessonExtractor(llm).distill(crit)
    assert out and out[0]["skill"] in SKILL_IDS


# ---------------------------------------------------------------------------
# Memory: skill column, scores, top_lessons(skill=...)
# ---------------------------------------------------------------------------
def test_add_lessons_accepts_dicts_and_filters_by_skill(tmp_path):
    db = tmp_path / "mem.db"
    with ExperienceStore(str(db)) as mem:
        mem.add_lessons([
            {"skill": "voice",    "text": "Cut hedging adverbs."},
            {"skill": "sourcing", "text": "Cite every number inline."},
            "A bare-string legacy lesson about openings.",
        ])
        all_l = mem.top_lessons(k=10)
        assert len(all_l) == 3
        voice_only = mem.top_lessons(k=10, skill="voice")
        assert [l["text"] for l in voice_only] == ["Cut hedging adverbs."]
        # Bare strings land under the default 'synthesis' bucket.
        synth = mem.top_lessons(k=10, skill="synthesis")
        assert any("legacy" in l["text"] for l in synth)


def test_record_skill_scores_and_skill_stats(tmp_path):
    db = tmp_path / "mem.db"
    with ExperienceStore(str(db)) as mem:
        rid = mem.start_run("topic", model="m")
        # Older then newer scores so trend is positive.
        mem.record_skill_scores(rid, {"voice": 4, "sourcing": 5})
        mem.record_skill_scores(rid, {"voice": 7, "sourcing": 6})
        mem.record_skill_scores(rid, {"voice": 8, "sourcing": 7})
        stats = {r["skill"]: r for r in mem.skill_stats(recent=10)}
        assert "voice" in stats and "sourcing" in stats
        assert stats["voice"]["n"] == 3
        assert stats["voice"]["last"] == 8  # most-recent first
        assert stats["voice"]["trend"] > 0


# ---------------------------------------------------------------------------
# Overlay groups by skill
# ---------------------------------------------------------------------------
def test_compile_overlay_groups_by_skill(tmp_path):
    db = tmp_path / "mem.db"
    out = tmp_path / "overlay.md"
    with ExperienceStore(str(db)) as mem:
        mem.add_lessons([
            {"skill": "voice",    "text": "Cut hedging adverbs."},
            {"skill": "sourcing", "text": "Cite every number inline."},
            {"skill": "voice",    "text": "Vary sentence length."},
        ])
        compile_overlay(mem, path=out)
    body = out.read_text(encoding="utf-8")
    # Section headings present
    assert "### " in body
    assert "Citation discipline" in body or "sourcing" in body
    assert "Voice" in body
    # Both voice rules appear under the same section before the next heading
    voice_idx = body.find("Voice")
    next_heading = body.find("### ", voice_idx + 1)
    voice_section = body[voice_idx: next_heading if next_heading > 0 else None]
    assert "Cut hedging adverbs." in voice_section
    assert "Vary sentence length."  in voice_section


def test_compile_overlay_empty(tmp_path):
    db = tmp_path / "mem.db"
    out = tmp_path / "overlay.md"
    with ExperienceStore(str(db)) as mem:
        compile_overlay(mem, path=out)
    assert "no lessons learned yet" in out.read_text(encoding="utf-8")
