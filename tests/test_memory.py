"""Tests for russell.memory.ExperienceStore."""
import os
import tempfile
import threading

import pytest

from russell.memory import ExperienceStore, _jaccard, _tokenize


@pytest.fixture()
def store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    s = ExperienceStore(path)
    yield s
    s.close()
    os.unlink(path)


# --- pure helpers ---------------------------------------------------------
def test_tokenize_drops_stopwords_and_short():
    toks = _tokenize("Write an article about local LLM tooling")
    assert "local" in toks and "llm" in toks and "tooling" in toks
    assert "an" not in toks and "the" not in toks


def test_tokenize_handles_chinese():
    toks = _tokenize("写一篇关于本地大模型推理栈的专题")
    # Chinese stop-words should drop, content tokens remain.
    assert "本地大模型推理栈" in toks or "本地大模型推理栈的专题" in toks or any(
        len(t) >= 3 for t in toks
    )


def test_jaccard_basic():
    assert _jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert _jaccard({"a"}, {"b"}) == 0.0
    assert _jaccard(set(), {"a"}) == 0.0


# --- end-to-end run lifecycle --------------------------------------------
def test_full_lifecycle(store):
    rid = store.start_run("local LLM tooling for content creators", "qwen3:30b")
    assert isinstance(rid, int)

    store.record_step(rid, 1, "search_web", {"query": "local LLM"},
                      [{"title": "x"}])
    store.record_step(rid, 2, "fetch_url", {"url": "http://x"},
                      {"error": "timeout"})  # observation with error
    store.finish_run(rid, status="done", article="# Final\n\nbody")

    rec = store.get(rid)
    assert rec is not None
    assert rec.status == "done"
    assert rec.article.startswith("# Final")
    assert rec.tool_summary == {"search_web": 1, "fetch_url": 1}


def test_rating_validates_range(store):
    rid = store.start_run("t", None)
    store.finish_run(rid, status="done", article="x")
    with pytest.raises(ValueError):
        store.rate(rid, 0)
    with pytest.raises(ValueError):
        store.rate(rid, 6)
    store.rate(rid, 4, notes="solid")
    assert store.get(rid).rating == 4
    assert store.get(rid).notes == "solid"


def test_recent_orders_newest_first(store):
    ids = [store.start_run(f"topic {i}", None) for i in range(3)]
    for i in ids:
        store.finish_run(i, status="done", article="x")
    rows = store.recent(limit=10)
    assert [r.id for r in rows] == list(reversed(ids))


# --- similarity + few-shot -----------------------------------------------
def test_similar_returns_overlapping_topics(store):
    a = store.start_run("local LLM tooling for content creators", None)
    store.finish_run(a, status="done", article="A")
    b = store.start_run("baking sourdough at altitude", None)
    store.finish_run(b, status="done", article="B")
    store.rate(a, 5)
    store.rate(b, 5)

    hits = store.similar("Should content creators self-host LLM?", k=3)
    assert hits and hits[0].id == a


def test_render_few_shot_buckets_by_rating(store):
    good = store.start_run("local LLM inference stack 2026", None)
    store.finish_run(good, status="done",
                     article="Lead paragraph about local inference.")
    store.rate(good, 5, notes="great structure")

    bad = store.start_run("local LLM hardware buyers guide", None)
    store.finish_run(bad, status="done",
                     article="Bad opening, vague claims.")
    store.rate(bad, 2, notes="too vague, no citations")

    rendered = store.render_few_shot(
        "Should I run LLM inference locally in 2026?"
    )
    assert "✅" in rendered and "★★★★★" in rendered
    assert "⚠️" in rendered and "★★" in rendered
    assert "great structure" in rendered
    assert "no citations" in rendered


def test_render_few_shot_empty_when_no_memory(store):
    assert store.render_few_shot("any topic") == ""


# --- thread-safety -------------------------------------------------------
def test_concurrent_writes_do_not_segfault(store):
    """Per-thread connections must not be shared (macOS Python 3.9 SQLite)."""
    def worker(i):
        rid = store.start_run(f"t{i}", None)
        store.record_step(rid, 1, "search_web", {"q": i}, [])
        store.finish_run(rid, status="done", article=f"a{i}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    s = store.stats()
    assert s["runs"] == 8


# --- stats ---------------------------------------------------------------
def test_stats_returns_aggregate(store):
    rid = store.start_run("t", None)
    store.record_step(rid, 1, "search_web", {}, [])
    store.record_step(rid, 2, "fetch_url", {}, {"error": "x"})
    store.finish_run(rid, status="done", article="a")
    store.rate(rid, 4)

    s = store.stats()
    assert s["runs"] == 1
    assert s["rated"] == 1
    assert s["avg_rating"] == 4.0
    actions = {t["action"]: t for t in s["tools"]}
    assert actions["fetch_url"]["errors"] == 1
    assert actions["search_web"]["errors"] == 0
