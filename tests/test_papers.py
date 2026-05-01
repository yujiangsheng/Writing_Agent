"""Tests for russell.papers (arXiv enhancements + PDF reading)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from russell import papers
from russell.tools import Scratchpad, build_default_registry


# ---------------------------------------------------------------------------
# Helpers — synthesise tiny PDFs for offline testing
# ---------------------------------------------------------------------------
def _build_text_pdf(tmp_path: Path, lines_per_page=("hello russell", "page two body")) -> Path:
    """Use pypdf to write a real, parseable two-page PDF."""
    pypdf = pytest.importorskip("pypdf")
    fitz = pytest.importorskip("fitz")
    out = tmp_path / "sample.pdf"
    doc = fitz.open()
    for line in lines_per_page:
        page = doc.new_page()
        page.insert_text((72, 72), line, fontsize=14)
    doc.save(str(out))
    doc.close()
    return out


# ---------------------------------------------------------------------------
# parse_pages
# ---------------------------------------------------------------------------
def test_parse_pages_all():
    assert papers.parse_pages(None, 5) == [0, 1, 2, 3, 4]
    assert papers.parse_pages("all", 3) == [0, 1, 2]


def test_parse_pages_ranges_and_singletons():
    assert papers.parse_pages("1-3,5", 10) == [0, 1, 2, 4]


def test_parse_pages_open_ended():
    assert papers.parse_pages("3-", 5) == [2, 3, 4]
    assert papers.parse_pages("-2", 5) == [0, 1]


def test_parse_pages_clamps_out_of_range():
    assert papers.parse_pages("8-20", 5) == []
    assert papers.parse_pages("0", 5) == []   # 1-based; 0 is invalid


# ---------------------------------------------------------------------------
# arXiv id resolution + PDF URL coercion
# ---------------------------------------------------------------------------
def test_normalise_arxiv_id_handles_versions():
    assert papers._normalise_arxiv_id("https://arxiv.org/abs/2310.06825v2") == "2310.06825"
    assert papers._normalise_arxiv_id("2310.06825") == "2310.06825"
    assert papers._normalise_arxiv_id("not an id") is None


def test_resolve_pdf_url_from_arxiv_abs():
    url = papers._resolve_pdf_url("https://arxiv.org/abs/2310.06825")
    assert "/pdf/" in url and "/abs/" not in url


def test_resolve_pdf_url_from_id():
    assert papers._resolve_pdf_url("2310.06825") == "https://arxiv.org/pdf/2310.06825.pdf"


def test_resolve_pdf_url_passthrough():
    assert papers._resolve_pdf_url("https://example.com/x.pdf") == "https://example.com/x.pdf"


def test_resolve_pdf_url_rejects_garbage():
    with pytest.raises(ValueError):
        papers._resolve_pdf_url("not a url and not an id either")


# ---------------------------------------------------------------------------
# download_pdf — local-file passthrough + caching (no network)
# ---------------------------------------------------------------------------
def test_download_pdf_returns_local_file_unchanged(tmp_path):
    src = tmp_path / "local.pdf"
    src.write_bytes(b"%PDF-1.4 stub")
    assert papers.download_pdf(str(src)) == src


def test_download_pdf_uses_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    calls = {"n": 0}

    class FakeResp:
        status_code = 200
        def raise_for_status(self): pass
        def iter_content(self, chunk_size=0):
            yield b"%PDF-1.4 fake"
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake_get(url, **kw):
        calls["n"] += 1
        return FakeResp()

    monkeypatch.setattr(papers.requests, "get", fake_get)

    p1 = papers.download_pdf("https://example.com/foo.pdf", cache_dir=cache)
    p2 = papers.download_pdf("https://example.com/foo.pdf", cache_dir=cache)
    assert p1 == p2
    assert calls["n"] == 1   # second call hit the cache
    assert p1.exists()


# ---------------------------------------------------------------------------
# extract_pdf_text on a real synthesised PDF
# ---------------------------------------------------------------------------
def test_extract_pdf_text_basic(tmp_path):
    pdf = _build_text_pdf(tmp_path, lines_per_page=("alpha line", "beta line", "gamma line"))
    out = papers.extract_pdf_text(str(pdf))
    assert out["total_pages"] == 3
    assert out["pages_returned"] == [1, 2, 3]
    assert "alpha" in out["pages"][0]["text"]
    assert "gamma" in out["pages"][2]["text"]


def test_extract_pdf_text_page_range(tmp_path):
    pdf = _build_text_pdf(tmp_path, lines_per_page=("p1", "p2", "p3", "p4"))
    out = papers.extract_pdf_text(str(pdf), pages="2-3")
    assert out["pages_returned"] == [2, 3]
    assert "p2" in out["pages"][0]["text"]


def test_extract_pdf_text_truncates(tmp_path):
    pdf = _build_text_pdf(tmp_path, lines_per_page=("xxxxxxx", "yyyyyyy"))
    out = papers.extract_pdf_text(str(pdf), max_chars=4)
    assert out["truncated"] is True


# ---------------------------------------------------------------------------
# Visual rendering
# ---------------------------------------------------------------------------
def test_render_pdf_pages_emits_png(tmp_path):
    pdf = _build_text_pdf(tmp_path)
    out = papers.render_pdf_pages(str(pdf), pages="1", dpi=72, max_pages=1)
    assert "error" not in out
    assert len(out["pages"]) == 1
    import base64
    raw = base64.b64decode(out["pages"][0]["png_base64"])
    assert raw.startswith(b"\x89PNG")


def test_describe_pdf_visual_calls_vision_model(tmp_path, monkeypatch):
    pdf = _build_text_pdf(tmp_path)

    class FakeR:
        def __init__(self, payload): self._p = payload
        def raise_for_status(self): pass
        def json(self): return self._p

    seen = {}
    def fake_post(url, json=None, timeout=None):
        seen["url"] = url
        seen["model"] = json["model"]
        seen["images_count"] = len(json["messages"][0]["images"])
        return FakeR({"message": {"content": "fig 1: a chart"}})

    monkeypatch.setattr(papers.requests, "post", fake_post)

    class FakeLLM:
        class _C:
            base_url = "http://localhost:11434"
            timeout = 10
        config = _C()

    out = papers.describe_pdf_visual(str(pdf), llm=FakeLLM(),
                                     pages="1", vision_model="qwen2.5vl:7b",
                                     max_pages=1)
    assert seen["model"] == "qwen2.5vl:7b"
    assert seen["images_count"] == 1
    assert out["pages"][0]["description"] == "fig 1: a chart"


# ---------------------------------------------------------------------------
# Tool wiring — make sure the new tools land in the registry
# ---------------------------------------------------------------------------
def test_default_registry_includes_paper_tools():
    reg = build_default_registry(Scratchpad(), enable_python=False)
    names = set(reg.names())
    assert {"search_academic", "arxiv_fetch", "read_pdf", "read_paper"} <= names
    # No vision tool when no LLM is provided.
    assert "read_pdf_visual" not in names


def test_default_registry_adds_visual_when_llm_present():
    class FakeLLM:
        class _C:
            base_url = "x"; timeout = 1
        config = _C()
    reg = build_default_registry(Scratchpad(), enable_python=False, llm=FakeLLM())
    assert "read_pdf_visual" in set(reg.names())


def test_search_academic_handles_missing_arxiv_pkg(monkeypatch):
    """Graceful error when the optional ``arxiv`` package is unavailable."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "arxiv":
            raise ImportError("no arxiv")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    out = papers.arxiv_search("anything")
    assert out and "error" in out[0]
