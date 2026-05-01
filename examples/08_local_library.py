"""Local document library demo.

Builds a tiny PDF + Markdown library on the fly, indexes it, and shows
how to use ``local_kb_query`` + ``read_pdf`` from the agent's tool registry.

Run::

    python examples/08_local_library.py
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from russell import library
from russell.tools import Scratchpad, build_default_registry


def _make_pdf(target: Path, lines):
    import fitz  # PyMuPDF
    doc = fitz.open()
    for line in lines:
        page = doc.new_page()
        page.insert_text((72, 72), line, fontsize=14)
    doc.save(str(target))
    doc.close()


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_pdf(root / "transformers.pdf",
                  ["Title: Attention Is All You Need",
                   "We propose the Transformer for sequence transduction."])
        _make_pdf(root / "diffusion.pdf",
                  ["Title: Denoising Diffusion Probabilistic Models",
                   "Diffusion models generate images via iterative denoising."])
        (root / "rag.md").write_text(
            "# RAG primer\n\nRetrieval-augmented generation pairs a retriever "
            "with an LLM at inference time.\n", encoding="utf-8")

        # Index (idempotent — second call is a no-op thanks to the cache).
        docs = library.index_library(root)
        print(f"indexed {len(docs)} documents under {root}")

        # Use through the tool registry, exactly as the agent would.
        os.environ["RUSSELL_LIBRARY_DIR"] = str(root)
        reg = build_default_registry(Scratchpad(), enable_python=False)

        for query in ("transformer attention", "denoising diffusion", "retrieval"):
            print(f"\n>>> local_kb_query({query!r})")
            for hit in reg.call("local_kb_query", {"query": query, "k": 3}):
                print(f"  [{hit['score']:>2}] {hit['title']}  ({hit['kind']})")
                for p in hit["pages"][:1]:
                    snippet = p["snippet"].replace("\n", " ")[:120]
                    print(f"        p.{p['page']}: {snippet}")

        print("\n>>> list_library()")
        listing = reg.call("list_library", {"limit": 10})
        for d in listing["documents"]:
            print(f"  - {d['title']}  [{d['kind']}, {d['pages']}p]")


if __name__ == "__main__":
    main()
