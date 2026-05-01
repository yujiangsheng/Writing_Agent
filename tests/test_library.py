"""Tests for russell.library — local PDF + text indexing and search."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from russell import library
from russell.tools import Scratchpad, build_default_registry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_pdf(target: Path, lines_per_page) -> Path:
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    for line in lines_per_page:
        page = doc.new_page()
        page.insert_text((72, 72), line, fontsize=14)
    doc.save(str(target))
    doc.close()
    return target


@pytest.fixture()
def tiny_lib(tmp_path):
    """A small mixed library: 2 PDFs + 1 markdown + 1 text file."""
    root = tmp_path / "library"
    (root / "subdir").mkdir(parents=True)

    _make_pdf(root / "transformers.pdf",
              ["Title: Attention Is All You Need",
               "We propose the Transformer architecture for sequence modelling."])
    _make_pdf(root / "subdir" / "diffusion.pdf",
              ["Title: Denoising Diffusion Probabilistic Models",
               "Diffusion models generate images via iterative denoising."])
    (root / "notes.md").write_text(
        "# My RAG notes\n\nRetrieval augmented generation pairs a retriever with an LLM.\n",
        encoding="utf-8")
    (root / "ignored.png").write_bytes(b"\x89PNG not a doc")
    (root / "scratch.txt").write_text("sequence to sequence learning thoughts.",
                                      encoding="utf-8")
    return root


@pytest.fixture()
def cache(tmp_path):
    return tmp_path / "cache"


# ---------------------------------------------------------------------------
# scan_library
# ---------------------------------------------------------------------------
def test_scan_library_finds_supported_files(tiny_lib):
    docs = library.scan_library(tiny_lib)
    names = sorted(d.path.name for d in docs)
    assert names == ["diffusion.pdf", "notes.md", "scratch.txt", "transformers.pdf"]
    kinds = {d.path.name: d.kind for d in docs}
    assert kinds["transformers.pdf"] == "pdf"
    assert kinds["notes.md"] == "text"


def test_scan_library_handles_missing_root(tmp_path):
    assert library.scan_library(tmp_path / "nope") == []


# ---------------------------------------------------------------------------
# index_library + caching
# ---------------------------------------------------------------------------
def test_index_library_extracts_text(tiny_lib, cache):
    docs = library.index_library(tiny_lib, cache_dir=cache)
    by_name = {d.path.name: d for d in docs}
    assert "Transformer" in by_name["transformers.pdf"].full_text
    assert by_name["notes.md"].title.startswith("My RAG notes")
    # Cache files written
    assert any(p.suffix == ".json" for p in cache.iterdir())


def test_index_library_uses_cache_on_second_call(tiny_lib, cache, monkeypatch):
    library.index_library(tiny_lib, cache_dir=cache)

    # Patch extraction to detect re-extraction.
    sentinel = {"called": 0}
    real = library._extract_text_doc

    def spy(doc):
        sentinel["called"] += 1
        return real(doc)

    monkeypatch.setattr(library, "_extract_text_doc", spy)
    library.index_library(tiny_lib, cache_dir=cache)
    assert sentinel["called"] == 0  # all hit cache


def test_index_library_force_reextracts(tiny_lib, cache, monkeypatch):
    library.index_library(tiny_lib, cache_dir=cache)
    sentinel = {"called": 0}
    real = library._extract_text_doc
    monkeypatch.setattr(library, "_extract_text_doc",
                        lambda d: (sentinel.__setitem__("called", sentinel["called"] + 1) or real(d)))
    library.index_library(tiny_lib, cache_dir=cache, force=True)
    assert sentinel["called"] >= 4  # all docs re-extracted


# ---------------------------------------------------------------------------
# search_library
# ---------------------------------------------------------------------------
def test_search_library_pdf_hit(tiny_lib, cache):
    hits = library.search_library("diffusion denoising",
                                  root=tiny_lib, cache_dir=cache)
    assert hits, "expected at least one hit"
    top = hits[0]
    assert top["path"].endswith("diffusion.pdf")
    assert top["score"] > 0
    assert any("denoising" in p["snippet"].lower() for p in top["pages"])


def test_search_library_text_hit(tiny_lib, cache):
    hits = library.search_library("retrieval augmented",
                                  root=tiny_lib, cache_dir=cache)
    paths = [h["path"] for h in hits]
    assert any(p.endswith("notes.md") for p in paths)


def test_search_library_title_bonus_outranks_body(tiny_lib, cache):
    # "Transformer" appears in the PDF; "Attention" too. Single rare query
    # should pull its specific paper to top.
    hits = library.search_library("attention", root=tiny_lib, cache_dir=cache)
    assert hits and hits[0]["path"].endswith("transformers.pdf")


def test_search_library_no_terms_returns_empty(tiny_lib, cache):
    assert library.search_library("   ", root=tiny_lib, cache_dir=cache) == []


def test_search_library_no_root_configured(monkeypatch):
    monkeypatch.delenv("RUSSELL_LIBRARY_DIR", raising=False)
    out = library.search_library("anything", root=None)
    assert out and "error" in out[0]


def test_search_library_missing_root(tmp_path):
    out = library.search_library("anything", root=tmp_path / "nope")
    assert out and "error" in out[0]


# ---------------------------------------------------------------------------
# Tool wiring
# ---------------------------------------------------------------------------
def test_local_kb_query_tool_uses_library(tiny_lib, monkeypatch):
    monkeypatch.setenv("RUSSELL_LIBRARY_DIR", str(tiny_lib))
    reg = build_default_registry(Scratchpad(), enable_python=False)
    out = reg.call("local_kb_query", {"query": "transformer"})
    assert out and "error" not in out[0]
    assert any(h["path"].endswith("transformers.pdf") for h in out)


def test_list_library_tool(tiny_lib, monkeypatch):
    monkeypatch.setenv("RUSSELL_LIBRARY_DIR", str(tiny_lib))
    reg = build_default_registry(Scratchpad(), enable_python=False)
    out = reg.call("list_library", {})
    assert out["count"] == 4
    assert {d["kind"] for d in out["documents"]} == {"pdf", "text"}


def test_local_kb_query_no_root(monkeypatch):
    monkeypatch.delenv("RUSSELL_LIBRARY_DIR", raising=False)
    monkeypatch.delenv("RUSSELL_KB_DIR", raising=False)
    reg = build_default_registry(Scratchpad(), enable_python=False)
    out = reg.call("local_kb_query", {"query": "anything"})
    assert out and "error" in out[0]


def test_library_dir_explicit_arg_overrides_env(tiny_lib):
    reg = build_default_registry(Scratchpad(), enable_python=False,
                                 library_dir=str(tiny_lib))
    out = reg.call("local_kb_query", {"query": "transformer"})
    assert out and "error" not in out[0]
