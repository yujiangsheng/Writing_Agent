"""Tests for russell.tools — registry behaviour & scratchpad semantics."""
import pytest

from russell.tools import Scratchpad, Tool, ToolRegistry, build_default_registry


def test_register_and_call():
    reg = ToolRegistry()
    reg.register(Tool("echo", "echo back", lambda x: {"x": x}, "(x)"))
    assert reg.call("echo", {"x": 42}) == {"x": 42}


def test_unknown_tool_returns_error():
    reg = ToolRegistry()
    out = reg.call("nope", {})
    assert "error" in out and "available" in out


def test_bad_args_returns_error_not_raise():
    reg = ToolRegistry()
    reg.register(Tool("needs_x", "", lambda x: x, "(x)"))
    out = reg.call("needs_x", {"y": 1})
    assert "error" in out and "bad arguments" in out["error"]


def test_double_register_raises():
    reg = ToolRegistry()
    reg.register(Tool("a", "", lambda: None, "()"))
    with pytest.raises(ValueError):
        reg.register(Tool("a", "", lambda: None, "()"))


def test_registry_is_insertion_ordered():
    reg = ToolRegistry()
    for name in ["c", "a", "b"]:
        reg.register(Tool(name, "", lambda: None, "()"))
    assert reg.names() == ["c", "a", "b"]


def test_manifest_has_one_line_per_tool():
    reg = ToolRegistry()
    reg.register(Tool("a", "first", lambda: None, "()"))
    reg.register(Tool("b", "second", lambda: None, "()"))
    lines = reg.manifest().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("- a()")


def test_scratchpad_save_read_roundtrip():
    sp = Scratchpad()
    sp.save("k", "hello")
    assert sp.read("k") == {"key": "k", "value": "hello"}


def test_scratchpad_read_missing():
    sp = Scratchpad()
    out = sp.read("missing")
    assert "error" in out and out["keys"] == []


def test_scratchpad_cite_appends():
    sp = Scratchpad()
    sp.cite("the sky is blue", "src1", "Rayleigh scattering")
    sp.cite("water is wet", "src2")
    assert len(sp.citations) == 2
    assert sp.citations[0]["source_id"] == "src1"


def test_default_registry_has_expected_tools_minus_python():
    sp = Scratchpad()
    reg = build_default_registry(sp, enable_python=False)
    expected = {"search_web", "fetch_url", "search_academic", "arxiv_fetch",
                "read_pdf", "read_paper", "local_kb_query", "list_library",
                "save_note", "read_note", "cite"}
    assert set(reg.names()) == expected


def test_default_registry_with_python():
    sp = Scratchpad()
    reg = build_default_registry(sp, enable_python=True)
    assert "python_exec" in reg.names()
