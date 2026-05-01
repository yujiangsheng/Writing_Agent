"""Paper-reading toolkit: arXiv search, PDF download/cache, text + visual extraction.

This module is the heart of Russell's "read a paper" capability. It is
intentionally split out of :mod:`russell.tools` because the logic is
substantial and worth testing on its own.

Public surface
--------------
* :func:`arxiv_search` — richer arXiv query (date, category, sort)
* :func:`arxiv_fetch`  — full metadata for one paper by id/url
* :func:`download_pdf` — fetch + on-disk cache (idempotent)
* :func:`extract_pdf_text` — page-ranged text extraction (pypdf)
* :func:`render_pdf_pages` — page → base64 PNG (PyMuPDF / fitz)
* :func:`describe_pdf_visual` — render + ask an Ollama vision model

Optional dependencies are imported lazily so the rest of Russell still works
when they are absent; tools that need them return a structured ``error``.
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import requests

if TYPE_CHECKING:  # pragma: no cover
    from .llm import OllamaClient


__all__ = [
    "arxiv_search", "arxiv_fetch",
    "download_pdf", "extract_pdf_text",
    "render_pdf_pages", "describe_pdf_visual",
    "default_cache_dir", "parse_pages",
]


_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


def default_cache_dir() -> Path:
    """Where downloaded PDFs live (overridable via ``RUSSELL_PDF_CACHE``)."""
    p = Path(os.environ.get("RUSSELL_PDF_CACHE",
                            Path.home() / ".cache" / "russell" / "pdfs"))
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------
_ARXIV_SORT = {
    "relevance": "Relevance",
    "submitted": "SubmittedDate",
    "updated":   "LastUpdatedDate",
}


def _normalise_arxiv_id(value: str) -> Optional[str]:
    m = _ARXIV_ID_RE.search(value or "")
    return m.group(1) if m else None


def arxiv_search(query: str, *, k: int = 5,
                 sort: str = "relevance",
                 category: Optional[str] = None,
                 since_year: Optional[int] = None) -> List[Dict[str, Any]]:
    """Enhanced arXiv search.

    Parameters
    ----------
    query       : keyword query (will be ANDed with category/year filters).
    k           : max number of results (1..50).
    sort        : ``relevance`` | ``submitted`` | ``updated``.
    category    : optional arXiv category like ``cs.LG``, ``stat.ML``.
    since_year  : drop entries published before this year.
    """
    try:
        import arxiv  # type: ignore
    except ImportError:
        return [{"error": "arxiv package not installed (pip install arxiv)"}]

    sort_key = _ARXIV_SORT.get(sort.lower(), "Relevance")
    parts: List[str] = []
    if query.strip():
        parts.append(f"all:{query.strip()}")
    if category:
        parts.append(f"cat:{category}")
    full_query = " AND ".join(parts) if parts else query

    search = arxiv.Search(
        query=full_query,
        max_results=max(1, min(int(k), 50)),
        sort_by=getattr(arxiv.SortCriterion, sort_key),
    )
    out: List[Dict[str, Any]] = []
    for res in search.results():
        if since_year and res.published and res.published.year < since_year:
            continue
        aid = _normalise_arxiv_id(res.entry_id) or res.get_short_id()
        out.append({
            "arxiv_id": aid,
            "title": res.title.strip(),
            "authors": [a.name for a in res.authors],
            "published": res.published.isoformat() if res.published else "",
            "primary_category": res.primary_category,
            "categories": list(res.categories),
            "abstract": (res.summary or "").strip(),
            "abs_url": res.entry_id,
            "pdf_url": res.pdf_url,
        })
    return out


def arxiv_fetch(id_or_url: str) -> Dict[str, Any]:
    """Fetch full metadata for a single arXiv paper."""
    try:
        import arxiv  # type: ignore
    except ImportError:
        return {"error": "arxiv package not installed"}
    aid = _normalise_arxiv_id(id_or_url)
    if not aid:
        return {"error": f"could not parse arXiv id from {id_or_url!r}"}
    try:
        res = next(arxiv.Search(id_list=[aid]).results())
    except StopIteration:
        return {"error": f"arXiv paper {aid} not found"}
    return {
        "arxiv_id": aid,
        "title": res.title.strip(),
        "authors": [a.name for a in res.authors],
        "published": res.published.isoformat() if res.published else "",
        "updated": res.updated.isoformat() if res.updated else "",
        "primary_category": res.primary_category,
        "categories": list(res.categories),
        "abstract": (res.summary or "").strip(),
        "abs_url": res.entry_id,
        "pdf_url": res.pdf_url,
        "doi": res.doi,
        "comment": res.comment,
    }


# ---------------------------------------------------------------------------
# PDF download (with cache)
# ---------------------------------------------------------------------------
def _resolve_pdf_url(url_or_id: str) -> str:
    """Accept arXiv ids/abs/URLs/raw HTTP URLs and return a fetchable PDF URL."""
    if url_or_id.startswith(("http://", "https://")):
        # Convert /abs/ URLs to /pdf/ when present.
        return url_or_id.replace("/abs/", "/pdf/")
    aid = _normalise_arxiv_id(url_or_id)
    if aid:
        return f"https://arxiv.org/pdf/{aid}.pdf"
    raise ValueError(f"not a URL or arXiv id: {url_or_id!r}")


def download_pdf(url_or_id: str, *,
                 cache_dir: Optional[Path] = None,
                 force: bool = False) -> Path:
    """Download a PDF (or return its cached copy). Returns the local path.

    If ``url_or_id`` is a local file path that already exists, it's returned
    unchanged so the same downstream code paths handle local + remote PDFs.
    """
    # Pass-through for files already on disk.
    p = Path(url_or_id).expanduser()
    if p.exists() and p.is_file():
        return p

    pdf_url = _resolve_pdf_url(url_or_id)
    target_dir = Path(cache_dir) if cache_dir else default_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(pdf_url.encode("utf-8")).hexdigest()[:16]
    name_hint = re.sub(r"[^\w.\-]+", "_", pdf_url.rsplit("/", 1)[-1])[:48] or "paper"
    target = target_dir / f"{digest}_{name_hint}"
    if not target.suffix:
        target = target.with_suffix(".pdf")

    if target.exists() and not force:
        return target

    r = requests.get(pdf_url, timeout=120, stream=True,
                     headers={"User-Agent": "Russell/0.3 (writing agent)"})
    r.raise_for_status()
    with open(target, "wb") as f:
        for chunk in r.iter_content(chunk_size=64 * 1024):
            if chunk:
                f.write(chunk)
    return target


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------
def parse_pages(spec: Optional[str], total: int) -> List[int]:
    """Parse a page spec like ``"1-3,5,9-"`` into a sorted unique list (0-based).

    Empty / None → all pages.
    """
    if not spec or not spec.strip() or spec.strip().lower() in ("all", "*"):
        return list(range(total))
    out: set = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start = int(a) if a else 1
            end = int(b) if b else total
        else:
            start = end = int(part)
        for i in range(start, end + 1):
            if 1 <= i <= total:
                out.add(i - 1)
    return sorted(out)


def extract_pdf_text(url_or_path: str, *,
                     pages: Optional[str] = None,
                     max_chars: int = 60000) -> Dict[str, Any]:
    """Extract selectable text from a PDF (downloads first if remote).

    Returns ``{path, total_pages, pages: [{page, text}], chars, truncated}``.
    """
    try:
        import pypdf  # type: ignore
    except ImportError:
        return {"error": "pypdf not installed (pip install pypdf)"}

    try:
        path = download_pdf(url_or_path)
    except (ValueError, requests.RequestException) as e:
        return {"error": f"download failed: {e}"}

    try:
        reader = pypdf.PdfReader(str(path))
    except Exception as e:  # noqa: BLE001
        return {"error": f"failed to open PDF: {e}"}

    total = len(reader.pages)
    indices = parse_pages(pages, total)
    out_pages: List[Dict[str, Any]] = []
    char_budget = max_chars
    truncated = False
    for idx in indices:
        if char_budget <= 0:
            truncated = True
            break
        try:
            txt = reader.pages[idx].extract_text() or ""
        except Exception:  # noqa: BLE001
            txt = ""
        txt = re.sub(r"[ \t]+\n", "\n", txt).strip()
        if len(txt) > char_budget:
            txt = txt[:char_budget] + "…"
            truncated = True
        char_budget -= len(txt)
        out_pages.append({"page": idx + 1, "text": txt})
    return {
        "path": str(path),
        "total_pages": total,
        "pages_returned": [p["page"] for p in out_pages],
        "pages": out_pages,
        "chars": sum(len(p["text"]) for p in out_pages),
        "truncated": truncated,
    }


# ---------------------------------------------------------------------------
# Visual extraction (multimodal)
# ---------------------------------------------------------------------------
def render_pdf_pages(url_or_path: str, *,
                     pages: Optional[str] = None,
                     dpi: int = 144,
                     max_pages: int = 4) -> Dict[str, Any]:
    """Render PDF pages to PNG and return them base64-encoded.

    Uses PyMuPDF (``fitz``) which ships its own renderer — no external
    Poppler/ImageMagick required. Capped at ``max_pages`` to keep memory
    + LLM context manageable.
    """
    try:
        import fitz  # type: ignore  # PyMuPDF
    except ImportError:
        return {"error": "PyMuPDF not installed (pip install pymupdf)"}

    try:
        path = download_pdf(url_or_path)
    except (ValueError, requests.RequestException) as e:
        return {"error": f"download failed: {e}"}

    try:
        doc = fitz.open(str(path))
    except Exception as e:  # noqa: BLE001
        return {"error": f"failed to open PDF: {e}"}

    indices = parse_pages(pages, doc.page_count)[:max_pages]
    total = doc.page_count
    zoom = max(0.5, min(dpi / 72.0, 4.0))
    matrix = fitz.Matrix(zoom, zoom)
    out: List[Dict[str, Any]] = []
    for idx in indices:
        page = doc.load_page(idx)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        png = pix.tobytes("png")
        out.append({
            "page": idx + 1,
            "width": pix.width,
            "height": pix.height,
            "png_base64": base64.b64encode(png).decode("ascii"),
        })
    requested = parse_pages(pages, total)
    doc.close()
    return {
        "path": str(path),
        "total_pages": total,
        "pages": out,
        "truncated": len(requested) > max_pages,
    }


def describe_pdf_visual(url_or_path: str, *,
                        llm: "OllamaClient",
                        pages: Optional[str] = None,
                        prompt: str = (
                            "Describe the figures, tables, equations and "
                            "layout on this page. Quote any captions verbatim."
                        ),
                        vision_model: Optional[str] = None,
                        dpi: int = 144,
                        max_pages: int = 3) -> Dict[str, Any]:
    """Render selected pages and ask an Ollama vision model to describe them.

    The vision model is independent of Russell's main writing model. Pass an
    explicit ``vision_model`` (e.g. ``"qwen2.5vl:7b"`` or ``"llava:13b"``);
    falls back to ``$RUSSELL_VISION_MODEL`` then ``llava``.
    """
    rendered = render_pdf_pages(url_or_path, pages=pages, dpi=dpi,
                                max_pages=max_pages)
    if "error" in rendered:
        return rendered
    pages_out = rendered.get("pages", [])
    if not pages_out:
        return {"error": "no pages rendered"}

    model = (vision_model or os.environ.get("RUSSELL_VISION_MODEL") or "llava")
    base = llm.config.base_url.rstrip("/")
    descriptions: List[Dict[str, Any]] = []
    for entry in pages_out:
        try:
            r = requests.post(
                f"{base}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "messages": [{
                        "role": "user",
                        "content": prompt,
                        "images": [entry["png_base64"]],
                    }],
                    "options": {"temperature": 0.2},
                },
                timeout=llm.config.timeout,
            )
            r.raise_for_status()
            text = r.json().get("message", {}).get("content", "").strip()
            descriptions.append({"page": entry["page"], "description": text})
        except requests.RequestException as e:
            descriptions.append({"page": entry["page"],
                                 "error": f"vision call failed: {e}"})

    return {
        "path": rendered["path"],
        "vision_model": model,
        "pages": descriptions,
    }
