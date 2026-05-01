"""Local document library: index + search over PDFs, Markdown, plain text.

This is the "give Russell a folder of papers and ask it to write" layer.
It complements :mod:`russell.papers` (which handles a *single* PDF on
demand) by maintaining a simple, cached, full-text index over an entire
directory of mixed documents.

Design
------
- Pure-Python, zero extra runtime deps beyond ``pypdf`` for the PDF case.
- Extraction is **cached on disk** keyed by ``(path, mtime, size)`` so a
  100-paper folder is parsed once, not on every query.
- Search is naive TF-style scoring (term-count + small title bonus).
  Adequate for "find the 5 papers that mention diffusion + scaling laws".
  Swap for embeddings later by replacing :func:`search_library` only.

Files supported
---------------
``.pdf`` (text layer extracted with pypdf), ``.md``, ``.markdown``,
``.txt``, ``.rst``.

Public API
----------
* :func:`scan_library`    — walk a directory, return :class:`Document` list
* :func:`index_library`   — extract + cache text for every doc (idempotent)
* :func:`search_library`  — TF search; returns hits with snippet + page
* :func:`default_cache_dir` — where extracted text is cached
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


__all__ = [
    "Document", "scan_library", "index_library", "search_library",
    "default_cache_dir", "default_library_dir",
    "TEXT_EXTENSIONS", "PDF_EXTENSION",
]


PDF_EXTENSION = ".pdf"
TEXT_EXTENSIONS = (".md", ".markdown", ".txt", ".rst")
_ALL_EXTENSIONS = (PDF_EXTENSION,) + TEXT_EXTENSIONS

_TOKEN_RE = re.compile(r"[A-Za-z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff\d_-]*")


def default_cache_dir() -> Path:
    """Where extracted text + index metadata live."""
    p = Path(os.environ.get("RUSSELL_LIBRARY_CACHE",
                            Path.home() / ".cache" / "russell" / "library"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_library_dir() -> Optional[Path]:
    """User's library root, configurable via ``$RUSSELL_LIBRARY_DIR``."""
    raw = os.environ.get("RUSSELL_LIBRARY_DIR")
    return Path(raw).expanduser() if raw else None


# ---------------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------------
@dataclass
class Document:
    """One indexable file on disk."""
    path: Path
    kind: str                                # "pdf" | "text"
    size: int
    mtime: float
    title: str = ""
    pages: List[Dict[str, Any]] = field(default_factory=list)
    """For PDFs: ``[{"page": int, "text": str}]``; for text: ``[{"page": 1, "text": full}]``."""

    @property
    def cache_key(self) -> str:
        h = hashlib.sha1(
            f"{self.path.resolve()}|{self.size}|{int(self.mtime)}".encode("utf-8")
        ).hexdigest()
        return h[:20]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.get("text", "") for p in self.pages)

    def to_summary(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "title": self.title,
            "kind": self.kind,
            "pages": len(self.pages),
            "size": self.size,
        }


# ---------------------------------------------------------------------------
# Scanning + extraction
# ---------------------------------------------------------------------------
def scan_library(root: Path,
                 extensions: Iterable[str] = _ALL_EXTENSIONS) -> List[Document]:
    """Walk ``root`` and return one bare :class:`Document` per supported file.

    Document text is *not* extracted yet — call :func:`index_library` for that.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    exts = tuple(e.lower() for e in extensions)
    out: List[Document] = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            if not name.lower().endswith(exts):
                continue
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            kind = "pdf" if name.lower().endswith(PDF_EXTENSION) else "text"
            out.append(Document(path=p, kind=kind,
                                size=st.st_size, mtime=st.st_mtime))
    out.sort(key=lambda d: str(d.path))
    return out


def _extract_text_doc(doc: Document) -> Document:
    """Extract pages for ``doc`` in-place. Best-effort, never raises."""
    if doc.kind == "pdf":
        try:
            import pypdf  # type: ignore
        except ImportError:
            doc.pages = []
            return doc
        try:
            reader = pypdf.PdfReader(str(doc.path))
        except Exception:
            doc.pages = []
            return doc
        # Title from PDF metadata when present, else filename stem.
        try:
            meta_title = (reader.metadata or {}).get("/Title", "") or ""
        except Exception:
            meta_title = ""
        doc.title = (str(meta_title).strip() or doc.path.stem).strip()
        for i, page in enumerate(reader.pages):
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            txt = re.sub(r"[ \t]+\n", "\n", txt).strip()
            doc.pages.append({"page": i + 1, "text": txt})
        return doc

    # text-like
    try:
        raw = doc.path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        raw = ""
    # First non-empty line, stripped of markdown header markers, makes a
    # decent default title.
    title = doc.path.stem
    for line in raw.splitlines():
        s = line.strip().lstrip("#").strip()
        if s:
            title = s[:160]
            break
    doc.title = title
    doc.pages = [{"page": 1, "text": raw}]
    return doc


def _cache_path(doc: Document, cache_dir: Path) -> Path:
    return cache_dir / f"{doc.cache_key}.json"


def _load_cached(doc: Document, cache_dir: Path) -> bool:
    cp = _cache_path(doc, cache_dir)
    if not cp.exists():
        return False
    try:
        data = json.loads(cp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    doc.title = data.get("title", "")
    doc.pages = data.get("pages", [])
    return True


def _save_cached(doc: Document, cache_dir: Path) -> None:
    cp = _cache_path(doc, cache_dir)
    try:
        cp.write_text(json.dumps({
            "title": doc.title,
            "pages": doc.pages,
            "path": str(doc.path),
        }, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def index_library(root: Path, *,
                  cache_dir: Optional[Path] = None,
                  force: bool = False) -> List[Document]:
    """Ensure every doc under ``root`` has its text extracted and cached.

    Returns the indexed :class:`Document` list. Idempotent: subsequent calls
    are nearly free until source files change (cache key embeds size+mtime).
    """
    cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    docs = scan_library(root)
    for d in docs:
        if not force and _load_cached(d, cache_dir):
            continue
        _extract_text_doc(d)
        _save_cached(d, cache_dir)
    return docs


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def _tokenise(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 2]


def _excerpt(text: str, terms: List[str], window: int = 240) -> Tuple[str, int]:
    """Return ``(snippet, hit_count)`` around the first matched term."""
    if not text:
        return "", 0
    low = text.lower()
    positions = [low.find(t) for t in terms if low.find(t) >= 0]
    hits = sum(low.count(t) for t in terms)
    if not positions:
        return text[:window].strip(), 0
    idx = min(positions)
    start = max(0, idx - window // 3)
    end = min(len(text), idx + window)
    snippet = text[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet, hits


def search_library(query: str, *,
                   root: Optional[Path] = None,
                   cache_dir: Optional[Path] = None,
                   k: int = 8,
                   per_doc_pages: int = 2) -> List[Dict[str, Any]]:
    """Search the indexed local library; return up to ``k`` matching docs.

    Each hit looks like::

        {"path": ..., "title": ..., "score": 12, "kind": "pdf",
         "pages": [{"page": 3, "snippet": "...", "hits": 4}, ...]}

    The agent typically uses this to surface candidates, then calls
    :func:`russell.papers.extract_pdf_text` (the ``read_pdf`` tool) to read
    the most promising hits in full.
    """
    root = root or default_library_dir()
    if root is None:
        return [{"error": "no library root configured. Set $RUSSELL_LIBRARY_DIR "
                 "or pass --library-dir / library_dir=…"}]
    if not Path(root).expanduser().is_dir():
        return [{"error": f"library dir not found: {root}"}]

    terms = _tokenise(query)
    if not terms:
        return []

    docs = index_library(root, cache_dir=cache_dir)
    scored: List[Dict[str, Any]] = []
    for d in docs:
        if not d.pages:
            continue
        title_low = d.title.lower()
        title_bonus = sum(2 * title_low.count(t) for t in terms)
        page_hits: List[Dict[str, Any]] = []
        total_score = title_bonus
        for entry in d.pages:
            txt = entry.get("text", "")
            if not txt:
                continue
            snippet, hits = _excerpt(txt, terms)
            if hits == 0:
                continue
            total_score += hits
            page_hits.append({
                "page": entry.get("page", 1),
                "snippet": snippet,
                "hits": hits,
            })
        if total_score == 0:
            continue
        page_hits.sort(key=lambda h: h["hits"], reverse=True)
        scored.append({
            "path": str(d.path),
            "title": d.title,
            "kind": d.kind,
            "score": total_score,
            "pages": page_hits[:per_doc_pages],
            "total_pages": len(d.pages),
        })
    scored.sort(key=lambda h: h["score"], reverse=True)
    return scored[:k]
