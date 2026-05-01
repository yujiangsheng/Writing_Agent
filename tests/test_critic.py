"""Tests for russell.critic and tool stats / overlay compilation."""
import os
import tempfile
from pathlib import Path

import pytest

from russell.critic import (
    Critic, CritiqueReport, LessonExtractor, Reviser,
    compile_overlay, _parse_lesson_list,
)
from russell.memory import ExperienceStore
from russell.tools import Scratchpad, Tool, ToolRegistry, build_default_registry


# ---------------------------------------------------------------------------
# Stub LLM
# ---------------------------------------------------------------------------
class StubLLM:
    """Minimal stand-in for OllamaClient.chat used in unit tests."""
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def chat(self, messages, stop=None):
        self.calls.append(messages)
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# CritiqueReport.parse
# ---------------------------------------------------------------------------
def test_critique_parse_clean_json():
    raw = '{"overall_score": 7, "scores": {"structure": 8, "evidence": 6}, ' \
          '"issues": [{"category":"voice","severity":"high",' \
          '"where":"lead","problem":"flat opening","fix":"open with a number"}], ' \
          '"summary": "good but flat lead"}'
    rep = CritiqueReport.parse(raw)
    assert rep.overall_score == 7
    assert rep.scores == {"structure": 8, "evidence": 6}
    assert rep.has_high_severity
    assert "flat lead" in rep.summary


def test_critique_parse_handles_fences_and_prose():
    raw = "Sure!\n```json\n{\"overall_score\": 5, \"issues\": []}\n```\n"
    rep = CritiqueReport.parse(raw)
    assert rep.overall_score == 5
    assert rep.issues == []
    assert not rep.has_high_severity


def test_critique_parse_garbage_returns_empty():
    rep = CritiqueReport.parse("the model spoke pure prose")
    assert rep.overall_score is None
    assert rep.issues == []


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------
def test_critic_review_calls_llm_with_article():
    llm = StubLLM(['{"overall_score": 6, "issues": [], "summary": "ok"}'])
    rep = Critic(llm).review("topic X", "Article body here.")
    assert rep.overall_score == 6
    assert "Article body here." in llm.calls[0][1]["content"]


def test_critic_review_short_circuits_on_empty_article():
    llm = StubLLM([])  # would raise IndexError if called
    rep = Critic(llm).review("topic", "   ")
    assert rep.overall_score is None
    assert rep.summary == "empty article"


# ---------------------------------------------------------------------------
# Reviser
# ---------------------------------------------------------------------------
def test_reviser_returns_original_when_no_issues():
    llm = StubLLM([])
    crit = CritiqueReport(overall_score=9)
    out = Reviser(llm).revise("topic", "the article", crit)
    assert out == "the article"


def test_reviser_invokes_llm_when_issues_present():
    llm = StubLLM(["# Revised article\n\nnew body"])
    crit = CritiqueReport(
        overall_score=4,
        issues=[{"category": "voice", "severity": "high",
                 "where": "lead", "problem": "flat", "fix": "open w/ number"}],
        summary="needs a stronger lead",
    )
    out = Reviser(llm).revise("topic", "old article", crit)
    assert out.startswith("# Revised article")
    # Issues serialised into the user message
    user = llm.calls[0][1]["content"]
    assert "open w/ number" in user
    assert "old article" in user


# ---------------------------------------------------------------------------
# LessonExtractor + parser
# ---------------------------------------------------------------------------
def test_parse_lesson_list_clean():
    raw = '["Open with a concrete number.", "Cite every quantitative claim."]'
    assert _parse_lesson_list(raw) == [
        {"skill": "synthesis", "text": "Open with a concrete number."},
        {"skill": "synthesis", "text": "Cite every quantitative claim."},
    ]


def test_parse_lesson_list_fenced_with_prose():
    raw = "Here are your lessons:\n```json\n[\"A\", \"BB\"]\n```\nthanks"
    # \"A\" is too short (< 5 chars) so dropped; "BB" also too short.
    out = _parse_lesson_list(raw)
    assert out == []


def test_parse_lesson_list_garbage_returns_empty():
    assert _parse_lesson_list("nope, no JSON here") == []


def test_lesson_extractor_skips_when_no_issues():
    llm = StubLLM([])
    crit = CritiqueReport(overall_score=9)
    assert LessonExtractor(llm).distill(crit) == []


def test_lesson_extractor_returns_parsed_strings():
    llm = StubLLM(['["Open with a concrete number or scene."]'])
    crit = CritiqueReport(
        overall_score=4,
        issues=[{"category": "voice", "severity": "high",
                 "where": "lead", "problem": "flat", "fix": "concretise"}],
    )
    out = LessonExtractor(llm).distill(crit)
    assert out == [{"skill": "synthesis",
                    "text": "Open with a concrete number or scene."}]


def test_lesson_extractor_returns_skill_tagged_objects():
    llm = StubLLM([
        '[{"skill": "sourcing", "text": "Cite every quantitative claim."},'
        ' {"skill": "voice",    "text": "Cut hedging adverbs from openers."}]'
    ])
    crit = CritiqueReport(
        overall_score=4,
        issues=[{"category": "sourcing", "severity": "high",
                 "where": "§2", "problem": "unsourced", "fix": "cite"}],
    )
    out = LessonExtractor(llm).distill(crit)
    skills = [d["skill"] for d in out]
    assert skills == ["sourcing", "voice"]


# ---------------------------------------------------------------------------
# Tool stats
# ---------------------------------------------------------------------------
def test_tool_stats_track_ok_and_errors():
    reg = ToolRegistry()
    reg.register(Tool("flaky", "", lambda x: ({"error": "bad"} if x < 0 else x),
                      "(x: int)"))
    reg.call("flaky", {"x": 1})
    reg.call("flaky", {"x": 2})
    reg.call("flaky", {"x": -1})  # error path
    s = reg.stats()["flaky"]
    assert s == {"calls": 3, "errors": 1, "ok_pct": 67}


def test_tool_stats_record_typeerror_as_failure():
    reg = ToolRegistry()
    reg.register(Tool("strict", "", lambda x: x, "(x)"))
    reg.call("strict", {"y": 1})  # bad args
    assert reg.stats()["strict"]["errors"] == 1


def test_manifest_omits_stats_until_three_samples():
    reg = ToolRegistry()
    reg.register(Tool("tool", "desc", lambda: 1, "()"))
    reg.call("tool", {})
    reg.call("tool", {})
    assert "recent:" not in reg.manifest()
    reg.call("tool", {})
    assert "recent: 3 calls" in reg.manifest()


def test_manifest_warns_when_flaky():
    reg = ToolRegistry()
    reg.register(Tool("bad", "desc",
                      lambda: {"error": "boom"}, "()"))
    for _ in range(5):
        reg.call("bad", {})
    manifest = reg.manifest()
    assert "currently flaky" in manifest


def test_default_registry_starts_with_clean_stats():
    reg = build_default_registry(Scratchpad(), enable_python=False)
    assert all(s["calls"] == 0 for s in reg.stats().values())


# ---------------------------------------------------------------------------
# Memory: critiques + lessons
# ---------------------------------------------------------------------------
@pytest.fixture()
def store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    s = ExperienceStore(path)
    yield s
    s.close()
    os.unlink(path)


def test_save_and_get_critique(store):
    rid = store.start_run("t", None)
    store.finish_run(rid, status="done", article="x")
    issues = [{"severity": "high", "category": "voice", "problem": "flat"}]
    raw = {"overall_score": 5, "issues": issues, "summary": "ok"}
    store.save_critique(rid, overall_score=5, issues=issues, raw=raw)
    got = store.get_critique(rid)
    assert got["overall_score"] == 5
    assert got["issues"] == issues


def test_add_lessons_dedupes_and_bumps_weight(store):
    n1 = store.add_lessons(["Open with a number.", "Cite every claim."])
    assert n1 == 2
    n2 = store.add_lessons(["Open with a number."])  # duplicate
    assert n2 == 0
    top = store.top_lessons(k=10)
    by_text = {l["text"]: l for l in top}
    assert by_text["Open with a number."]["weight"] == 2.0
    assert by_text["Cite every claim."]["weight"] == 1.0


def test_top_lessons_orders_by_weight(store):
    store.add_lessons(["Lesson A."])
    store.add_lessons(["Lesson B."])
    store.add_lessons(["Lesson B."])  # bump B
    top = store.top_lessons(k=10)
    assert top[0]["text"] == "Lesson B."


def test_forget_lesson(store):
    store.add_lessons(["Disposable lesson."])
    lid = store.top_lessons(k=10)[0]["id"]
    assert store.forget_lesson(lid) is True
    assert store.forget_lesson(lid) is False  # already gone


# ---------------------------------------------------------------------------
# Overlay compilation
# ---------------------------------------------------------------------------
def test_compile_overlay_writes_top_lessons(store, tmp_path):
    store.add_lessons(["Open with a number.", "Cite every claim."])
    store.add_lessons(["Open with a number."])  # bump weight to 2
    target = tmp_path / "prompt.overlay.md"
    path = compile_overlay(store, k=5, path=target)
    text = path.read_text(encoding="utf-8")
    assert "Open with a number." in text
    assert "Cite every claim." in text
    assert "\u00d72" in text  # weight annotation for the duplicate
    # Order: heavier lesson first
    assert text.index("Open with a number.") < text.index("Cite every claim.")


def test_compile_overlay_handles_empty(store, tmp_path):
    target = tmp_path / "prompt.overlay.md"
    path = compile_overlay(store, path=target)
    assert "no lessons learned yet" in path.read_text(encoding="utf-8")
