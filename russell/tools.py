"""Built-in tools for Russell.

Each tool is a Python callable wrapped with metadata (`Tool`). The agent loop
introspects the registry to:

1. Build the *manifest* shown to the LLM inside the system prompt.
2. Dispatch JSON tool calls (``{"action": ..., "args": {...}}``) coming back
   from the model.

Tool functions MUST return JSON-serialisable Python objects. Errors are
returned as ``{"error": "..."}`` rather than raised, so a single bad call
never crashes the agent loop.

Sections
--------
* :class:`Tool`, :class:`ToolRegistry` — registration & dispatch
* :class:`Scratchpad` — cross-step shared state (notes, citations, evidence)
* private functions ``_search_web`` / ``_fetch_url`` / ... — implementations
* :func:`build_default_registry` — factory that wires the standard 8 tools
"""
from __future__ import annotations

import contextlib
import io
import json
import multiprocessing as mp
import os
import re
import textwrap
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, TYPE_CHECKING

import requests

from . import library, papers

if TYPE_CHECKING:  # pragma: no cover
    from .llm import OllamaClient


__all__ = ["Tool", "ToolRegistry", "Scratchpad", "build_default_registry"]


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
@dataclass
class Tool:
    """Metadata + callable for a single agent-callable tool.

    Attributes
    ----------
    name        : the identifier the LLM uses in ``"action": <name>``.
    description : one-line summary shown in the manifest.
    fn          : the Python callable invoked with keyword args.
    schema      : human-readable signature like ``"(query: str, k: int = 5)"``.
                  Russell does not enforce it programmatically — it's purely
                  documentation that the LLM reads.
    """
    name: str
    description: str
    fn: Callable[..., Any]
    schema: str


class ToolRegistry:
    """Insertion-ordered registry of :class:`Tool` instances.

    Order matters: it determines the order in the manifest shown to the LLM,
    which biases which tool the model reaches for first. Put safer / more
    useful tools earlier.

    The registry also keeps a small **sliding window of recent results** per
    tool. This lets the manifest expose live success/error rates so the LLM
    can avoid currently-flaky tools ("recent: 8 calls, 3 errors → 62% ok").
    """

    # Window size for per-tool recent-results tracking. 20 is a reasonable
    # balance: long enough to be informative, short enough to drop stale
    # failures within a single session.
    HISTORY_WINDOW = 20

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        # tool name → deque of bools (True=ok, False=error), max len HISTORY_WINDOW
        self._history: Dict[str, Deque[bool]] = {}

    # registration ------------------------------------------------------
    def register(self, tool: Tool) -> "ToolRegistry":
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        self._history[tool.name] = deque(maxlen=self.HISTORY_WINDOW)
        return self  # allow fluent chaining

    # introspection -----------------------------------------------------
    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools)

    def stats(self) -> Dict[str, Dict[str, int]]:
        """Return per-tool {calls, errors, ok_pct} over the sliding window."""
        out: Dict[str, Dict[str, int]] = {}
        for name, hist in self._history.items():
            n = len(hist)
            errors = sum(1 for ok in hist if not ok)
            ok_pct = int(round(100 * (n - errors) / n)) if n else 100
            out[name] = {"calls": n, "errors": errors, "ok_pct": ok_pct}
        return out

    def manifest(self) -> str:
        """Format the registry as a bullet list for inclusion in the prompt.

        When a tool has recent history, append a compact stats hint so the
        LLM can avoid currently-flaky tools.
        """
        lines: List[str] = []
        stats = self.stats()
        for t in self._tools.values():
            line = f"- {t.name}{t.schema} — {t.description}"
            s = stats[t.name]
            if s["calls"] >= 3:
                # Surface only after a few samples so a single bad call doesn't
                # scare the model away from a tool.
                hint = f"recent: {s['calls']} calls, {s['errors']} errors, {s['ok_pct']}% ok"
                if s["ok_pct"] < 60:
                    hint += " ⚠️ currently flaky — prefer alternatives"
                line += f" [{hint}]"
            lines.append(line)
        return "\n".join(lines)

    # dispatch ----------------------------------------------------------
    def call(self, name: str, kwargs: Dict[str, Any]) -> Any:
        """Invoke a tool by name. Never raises; errors → ``{"error": ...}``."""
        tool = self.get(name)
        if tool is None:
            return {"error": f"unknown tool: {name}", "available": self.names()}
        try:
            result = tool.fn(**kwargs)
        except TypeError as e:  # bad signature from the LLM
            self._record_result(name, ok=False)
            return {"error": f"bad arguments for {name}: {e}"}
        except Exception as e:  # noqa: BLE001 — protect the agent loop
            self._record_result(name, ok=False)
            return {"error": f"{type(e).__name__}: {e}"}
        ok = not (isinstance(result, dict) and "error" in result)
        self._record_result(name, ok=ok)
        return result

    def _record_result(self, name: str, *, ok: bool) -> None:
        hist = self._history.get(name)
        if hist is not None:
            hist.append(ok)


# ---------------------------------------------------------------------------
# Scratchpad — cross-step shared state
# ---------------------------------------------------------------------------
class Scratchpad:
    """Mutable working memory accessible from multiple tools.

    The agent itself never reads from the scratchpad directly; instead the LLM
    drives ``save_note`` / ``read_note`` / ``cite`` actions. After a run, the
    application can read the public attributes for audit purposes::

        agent = Russell()
        agent.run("...")
        agent.scratch.citations  # list of {claim, source_id, quote}
    """

    def __init__(self) -> None:
        self.notes: Dict[str, str] = {}
        self.citations: List[Dict[str, str]] = []
        self.evidence: List[Dict[str, Any]] = []

    def save(self, key: str, value: str) -> Dict[str, Any]:
        self.notes[key] = value
        return {"ok": True, "key": key, "size": len(value)}

    def read(self, key: str) -> Dict[str, Any]:
        if key not in self.notes:
            return {"error": f"no such note: {key}", "keys": list(self.notes)}
        return {"key": key, "value": self.notes[key]}

    def cite(self, claim: str, source_id: str, quote: str = "") -> Dict[str, Any]:
        self.citations.append(
            {"claim": claim, "source_id": source_id, "quote": quote}
        )
        return {"ok": True, "n_citations": len(self.citations)}


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------
# search_web ----------------------------------------------------------------
def _import_ddgs():
    """Import the DuckDuckGo client.

    The package was renamed ``duckduckgo_search`` → ``ddgs`` in 2025. Try the
    new name first, fall back to the old to remain compatible with both.
    """
    try:
        from ddgs import DDGS  # type: ignore
        return DDGS
    except ImportError:
        pass
    try:
        from duckduckgo_search import DDGS  # type: ignore
        return DDGS
    except ImportError:
        return None


def _search_web(query: str, k: int = 5) -> List[Dict[str, str]]:
    """DuckDuckGo full-text search."""
    DDGS = _import_ddgs()
    if DDGS is None:
        return [{"error": "neither `ddgs` nor `duckduckgo_search` is installed"}]
    out: List[Dict[str, str]] = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=k):
            out.append({
                "title":   r.get("title", ""),
                "url":     r.get("href") or r.get("url", ""),
                "snippet": r.get("body", ""),
            })
    return out


# fetch_url -----------------------------------------------------------------
_USER_AGENT = (
    "Mozilla/5.0 (compatible; RussellWritingAgent/0.1; "
    "+https://github.com/your-org/russell)"
)


def _fetch_url(url: str, max_chars: int = 12000) -> Dict[str, Any]:
    """Fetch a URL and return its main text (boilerplate stripped)."""
    try:
        import trafilatura  # type: ignore
    except ImportError:
        trafilatura = None  # type: ignore

    try:
        r = requests.get(url, headers={"User-Agent": _USER_AGENT}, timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        return {"error": f"fetch failed: {e}", "url": url}

    text, title = "", ""
    if trafilatura is not None:
        extracted = trafilatura.extract(
            r.text, include_comments=False, include_tables=False,
            with_metadata=True, output_format="json",
        )
        if extracted:
            try:
                meta = json.loads(extracted)
                text = meta.get("text", "") or ""
                title = meta.get("title", "") or ""
            except json.JSONDecodeError:
                text = extracted
    if not text:
        # crude fallback: strip tags + collapse whitespace
        text = re.sub(r"<[^>]+>", " ", r.text)
        text = re.sub(r"\s+", " ", text).strip()

    return {
        "url": url,
        "title": title,
        "text": text[:max_chars],
        "truncated": len(text) > max_chars,
    }


# search_academic -----------------------------------------------------------
def _search_academic(query: str, k: int = 5,
                     sort: str = "relevance",
                     category: Optional[str] = None,
                     since_year: Optional[int] = None) -> List[Dict[str, Any]]:
    """Enhanced arXiv search — see :func:`russell.papers.arxiv_search`."""
    return papers.arxiv_search(query, k=k, sort=sort,
                               category=category, since_year=since_year)


def _arxiv_fetch(id_or_url: str) -> Dict[str, Any]:
    """Full metadata for one arXiv paper."""
    return papers.arxiv_fetch(id_or_url)


def _read_pdf(url_or_path: str, pages: Optional[str] = None,
              max_chars: int = 60000) -> Dict[str, Any]:
    """Extract selectable text from a (local or remote) PDF."""
    return papers.extract_pdf_text(url_or_path, pages=pages, max_chars=max_chars)


def _read_paper(id_or_url: str, pages: str = "1-12",
                max_chars: int = 40000) -> Dict[str, Any]:
    """One-shot “read an arXiv paper”: fetch metadata + extract early pages.

    Default page window covers a typical 8–12-page paper end-to-end. Pass
    ``pages="all"`` to force full extraction.
    """
    meta = papers.arxiv_fetch(id_or_url)
    if "error" in meta:
        # Maybe the user passed a non-arXiv URL — try plain PDF extraction.
        text = papers.extract_pdf_text(id_or_url, pages=pages, max_chars=max_chars)
        if "error" in text:
            return meta
        return {"meta": None, "body": text}
    body = papers.extract_pdf_text(meta["pdf_url"], pages=pages, max_chars=max_chars)
    return {"meta": meta, "body": body}


def _make_read_pdf_visual(llm: "OllamaClient", default_vision_model: Optional[str]):
    def _read_pdf_visual(url_or_path: str, pages: str = "1",
                         prompt: Optional[str] = None,
                         vision_model: Optional[str] = None,
                         max_pages: int = 3) -> Dict[str, Any]:
        """Render PDF pages and describe them with a vision LLM."""
        kwargs: Dict[str, Any] = {
            "pages": pages, "max_pages": max_pages,
            "vision_model": vision_model or default_vision_model,
        }
        if prompt is not None:
            kwargs["prompt"] = prompt
        return papers.describe_pdf_visual(url_or_path, llm=llm, **kwargs)
    return _read_pdf_visual


# local_kb_query / library --------------------------------------------------
def _make_library_tools(library_dir: Optional[str]):
    """Build closures that bind the configured library root.

    The agent sees two related tools:
    * ``local_kb_query``  — full-text search over the configured folder of
      PDFs / Markdown / text notes (TF scoring + snippet excerpting).
    * ``list_library``    — enumerate every indexed document with title +
      page count, useful when the user asks “what's in our library?”.
    """
    from pathlib import Path as _P

    def _resolve_root(override: Optional[str]) -> Optional[_P]:
        raw = override or library_dir or os.environ.get("RUSSELL_LIBRARY_DIR") \
              or os.environ.get("RUSSELL_KB_DIR")
        return _P(raw).expanduser() if raw else None

    def _local_kb_query(query: str, k: int = 8,
                        library_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        root = _resolve_root(library_dir)
        if root is None:
            return [{"error": "no library root configured. Set $RUSSELL_LIBRARY_DIR "
                              "or pass --library-dir / library_dir=..."}]
        return library.search_library(query, root=root, k=k)

    def _list_library(library_dir: Optional[str] = None,
                      limit: int = 50) -> Dict[str, Any]:
        root = _resolve_root(library_dir)
        if root is None:
            return {"error": "no library root configured"}
        docs = library.index_library(root)
        return {
            "root": str(root),
            "count": len(docs),
            "documents": [d.to_summary() for d in docs[:max(1, int(limit))]],
            "truncated": len(docs) > limit,
        }

    return _local_kb_query, _list_library


# python_exec ---------------------------------------------------------------
def _python_exec_worker(code: str, q: "mp.Queue") -> None:
    """Worker entrypoint for ``_python_exec``; runs in a fresh process."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(  # noqa: S102 — sandboxed by process boundary + timeout
                compile(code, "<russell-sandbox>", "exec"),
                {"__name__": "__sandbox__"},
            )
        q.put({"stdout": buf.getvalue()})
    except Exception as e:  # noqa: BLE001
        q.put({"stdout": buf.getvalue(), "error": f"{type(e).__name__}: {e}"})


def _python_exec(code: str, timeout: int = 15) -> Dict[str, Any]:
    """Run user code in a separate process with a wall-clock timeout.

    Soft sandbox: it isolates Python state and bounds runtime, but does NOT
    restrict filesystem or network access. When exposing Russell to untrusted
    prompts, run the whole agent inside a container or restricted user account.
    """
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_python_exec_worker, args=(textwrap.dedent(code), q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join(1)
        return {"error": f"timeout after {timeout}s"}
    return q.get() if not q.empty() else {"error": "no output"}


# ---------------------------------------------------------------------------
# Default registry factory
# ---------------------------------------------------------------------------
def build_default_registry(
    scratch: Scratchpad,
    *,
    enable_python: bool = True,
    kb_dir: Optional[str] = None,
    library_dir: Optional[str] = None,
    llm: Optional["OllamaClient"] = None,
    vision_model: Optional[str] = None,
) -> ToolRegistry:
    """Wire the standard tool set.

    Parameters
    ----------
    scratch       : the shared :class:`Scratchpad` instance to bind notes/cite
                    tools to. Russell creates one per agent.
    enable_python : if False, the ``python_exec`` tool is omitted entirely
                    (recommended in untrusted environments).
    kb_dir        : override the local-KB directory (defaults to
                    ``$RUSSELL_KB_DIR`` or ``./kb``).
    llm           : an :class:`OllamaClient`; required to enable the visual
                    PDF tool. When omitted, ``read_pdf_visual`` is skipped.
    vision_model  : default vision model name for ``read_pdf_visual``
                    (e.g. ``"qwen2.5vl:7b"``, ``"llava:13b"``).
    """
    reg = ToolRegistry()
    _local_kb_query, _list_library = _make_library_tools(library_dir or kb_dir)
    reg.register(Tool(
        name="search_web",
        schema="(query: str, k: int = 5)",
        description="DuckDuckGo web search. Returns title/url/snippet list.",
        fn=_search_web,
    ))
    reg.register(Tool(
        name="fetch_url",
        schema="(url: str)",
        description="Fetch and clean a single URL's main text.",
        fn=_fetch_url,
    ))
    reg.register(Tool(
        name="search_academic",
        schema="(query: str, k: int = 5, sort: str = 'relevance', "
               "category: str = None, since_year: int = None)",
        description="arXiv search. sort ∈ {relevance, submitted, updated}. "
                    "category like 'cs.LG'. Returns arxiv_id, title, authors, "
                    "abstract, pdf_url.",
        fn=_search_academic,
    ))
    reg.register(Tool(
        name="arxiv_fetch",
        schema="(id_or_url: str)",
        description="Full metadata for one arXiv paper (id, abs URL, or pdf URL).",
        fn=_arxiv_fetch,
    ))
    reg.register(Tool(
        name="read_pdf",
        schema="(url_or_path: str, pages: str = None, max_chars: int = 60000)",
        description="Extract text from a PDF (URL, local path, or arXiv id). "
                    "`pages` like '1-3,5,9-' or 'all'.",
        fn=_read_pdf,
    ))
    reg.register(Tool(
        name="read_paper",
        schema="(id_or_url: str, pages: str = '1-12', max_chars: int = 40000)",
        description="One-shot: fetch arXiv metadata + extract paper body text. "
                    "Best entry point when given a paper id or URL.",
        fn=_read_paper,
    ))
    if llm is not None:
        reg.register(Tool(
            name="read_pdf_visual",
            schema="(url_or_path: str, pages: str = '1', prompt: str = None, "
                   "vision_model: str = None, max_pages: int = 3)",
            description="Render PDF pages and have a vision LLM describe them "
                       "(figures, tables, equations). Requires a multimodal "
                       "Ollama model like 'llava' or 'qwen2.5vl'.",
            fn=_make_read_pdf_visual(llm, vision_model),
        ))
    reg.register(Tool(
        name="local_kb_query",
        schema="(query: str, k: int = 8, library_dir: str = None)",
        description="Full-text search over your local document library "
                    "(PDFs + md/txt/rst). Returns hits with file path, "
                    "page number, and snippet — use `read_pdf` to read the "
                    "full match.",
        fn=_local_kb_query,
    ))
    reg.register(Tool(
        name="list_library",
        schema="(library_dir: str = None, limit: int = 50)",
        description="Enumerate every document in the local library with "
                    "title and page count.",
        fn=_list_library,
    ))
    if enable_python:
        reg.register(Tool(
            name="python_exec",
            schema="(code: str)",
            description="Run Python in a sandboxed subprocess (15s timeout).",
            fn=_python_exec,
        ))
    reg.register(Tool(
        name="save_note",
        schema="(key: str, value: str)",
        description="Persist a string into the cross-step scratchpad.",
        fn=scratch.save,
    ))
    reg.register(Tool(
        name="read_note",
        schema="(key: str)",
        description="Retrieve a previously saved scratchpad note.",
        fn=scratch.read,
    ))
    reg.register(Tool(
        name="cite",
        schema="(claim: str, source_id: str, quote: str = '')",
        description="Register a claim↔source mapping for the bibliography.",
        fn=scratch.cite,
    ))
    return reg
