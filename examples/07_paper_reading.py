"""Demo of Russell's paper-reading toolkit (no network required).

Walks through the new ``russell.papers`` module end-to-end using a
synthesised local PDF, so the example runs offline. Replace the local
file with an arXiv id like ``"2310.06825"`` to do the real thing
(requires network + the optional ``arxiv`` package).

Run::

    python examples/07_paper_reading.py
"""
from __future__ import annotations

import base64
import tempfile
from pathlib import Path

from russell import papers


def make_demo_pdf(target: Path) -> Path:
    """Build a tiny 2-page PDF using PyMuPDF so the demo needs no network."""
    import fitz  # type: ignore
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 90), "Title: Attention Is All You Need (demo)", fontsize=16)
    p1.insert_text((72, 130), "Abstract: We propose the Transformer, a new "
                              "neural network architecture...", fontsize=11)
    p2 = doc.new_page()
    p2.insert_text((72, 90), "Section 2: Background", fontsize=14)
    p2.insert_text((72, 120), "Recurrent and convolutional models dominate "
                              "sequence modelling.", fontsize=11)
    doc.save(str(target))
    doc.close()
    return target


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        pdf = make_demo_pdf(Path(td) / "demo.pdf")

        print("=" * 72)
        print("1. parse_pages — flexible page selectors")
        print("=" * 72)
        for spec, total in [(None, 5), ("1-3,5", 10), ("3-", 5)]:
            print(f"  parse_pages({spec!r:>10}, total={total}) "
                  f"-> {papers.parse_pages(spec, total)}")

        print("\n" + "=" * 72)
        print("2. extract_pdf_text — selectable text by page range")
        print("=" * 72)
        out = papers.extract_pdf_text(str(pdf), pages="1-2", max_chars=400)
        print(f"  total_pages = {out['total_pages']}")
        print(f"  pages       = {out['pages_returned']}")
        for p in out["pages"]:
            print(f"  --- page {p['page']} ---\n  {p['text'][:160]}")

        print("\n" + "=" * 72)
        print("3. render_pdf_pages — base64 PNG ready for any vision model")
        print("=" * 72)
        rendered = papers.render_pdf_pages(str(pdf), pages="1", dpi=120)
        page = rendered["pages"][0]
        png = base64.b64decode(page["png_base64"])
        out_png = Path(td) / "page1.png"
        out_png.write_bytes(png)
        print(f"  page 1 -> {page['width']}x{page['height']}, "
              f"{len(png)} bytes -> {out_png}")
        print(f"  PNG header magic: {png[:8].hex()}  (expect 89504e470d0a1a0a)")

        print("\n" + "=" * 72)
        print("4. arxiv_search — try real query (skipped if package missing)")
        print("=" * 72)
        try:
            hits = papers.arxiv_search("retrieval augmented generation",
                                       k=3, sort="submitted",
                                       category="cs.CL", since_year=2024)
            for h in hits:
                if "error" in h:
                    print(f"  (skipped: {h['error']})")
                    break
                print(f"  [{h['arxiv_id']}] {h['title']}")
                print(f"      {', '.join(h['authors'][:3])}"
                      f"{'...' if len(h['authors']) > 3 else ''}"
                      f"  ({h['primary_category']}, {h['published'][:10]})")
        except Exception as e:  # noqa: BLE001
            print(f"  arXiv call failed (offline?): {e}")

        print("\n" + "=" * 72)
        print("5. Plug into Russell")
        print("=" * 72)
        print("  from russell import Russell")
        print("  from russell.agent import AgentConfig, LLMConfig")
        print("  agent = Russell(config=AgentConfig(")
        print("      llm=LLMConfig(model='qwen3:30b'),")
        print("      vision_model='qwen2.5vl:7b',  # for read_pdf_visual")
        print("  ))")
        print("  agent.run('用三段总结 arxiv:2310.06825 这篇论文的贡献')")


if __name__ == "__main__":
    main()
