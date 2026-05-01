# Russell — a self-evolving local-LLM writing agent

> *"The good life is one inspired by love and guided by knowledge."*
> — Bertrand Russell

Russell is a small, dependency-light **ReAct writing agent** that runs entirely
on your machine via [Ollama](https://ollama.com). It loads a 7-phase Aletheia
workflow from [prompt.md](prompt.md), calls a curated set of research tools
(web, arXiv, local PDF library, vision-capable PDF reader), and emits
publish-ready Markdown — with a CLI, a web UI, and a tiny Python API.

What makes Russell different from a generic ReAct loop:

- **Eight named skills** (web research, paper reading, library reading,
  citation discipline, synthesis, voice, accuracy, tool selection) make
  capabilities explicit instead of implicit.
- **Self-evolution loop:** every finished article can be auto-critiqued, the
  Critic's verdict drives a Reviser pass, and the lessons learned are
  distilled, **tagged by skill**, and re-injected into future system prompts.
- **Per-skill score history** lets you see which competencies are improving
  over time (`russell --skill-stats`).
- **Three reading modes:** open-web, arXiv (full-text PDF + figure-aware
  vision), and your **local document library** (any folder of PDFs +
  Markdown / text — indexed, searchable, citable).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-113%20passing-brightgreen.svg)](tests/)
[![Version](https://img.shields.io/badge/version-0.4.0-purple.svg)](CHANGELOG.md)

---

## Highlights

- **100 % local.** No API keys, no telemetry, no cloud round-trips.
- **Auto-discovery.** Russell finds the best chat model already pulled into
  Ollama (`qwen3:30b`, `deepseek-r1`, `llama3`, …) and uses it.
- **Robust JSON action protocol.** Forgiving parser handles markdown fences,
  prose wrappers, and braces inside string literals.
- **13 built-in tools** plus a one-line API to add your own.
- **Self-improvement that ships:** Critic → Reviser → LessonExtractor →
  prompt overlay, all auditable in SQLite.
- **Visual PDF reading** via Ollama vision models (`llava`, `qwen2.5vl`).
- **Two front-ends.** A scriptable `russell` CLI and a single-page Flask UI
  (`russell-web`) with live SSE progress, cancel, and shutdown.
- **Auditable.** Every Thought / Action / Observation is recorded, plus
  per-run critique and per-skill scores in `~/.russell/memory.db`.

---

## Install

```bash
git clone https://github.com/your-org/russell.git
cd russell
pip install -e .                  # core install
pip install -e '.[papers]'        # add pypdf + pymupdf for PDF reading
pip install -e '.[dev]'           # pytest + ruff
```

Make sure Ollama is running and you have at least one chat model pulled:

```bash
ollama serve &
ollama pull qwen3:30b             # or llama3, deepseek-r1, mistral, …
ollama pull qwen2.5vl:7b          # optional: vision model for read_pdf_visual
```

---

## Quickstart

### CLI

```bash
russell "Why local LLMs matter in 2026 — 1500 words."
russell --list-models                          # what's pulled in Ollama
russell --list-skills                          # Russell's named competencies
echo "...your topic..." | russell --stdin -v   # stdin + verbose tracing
```

Run with self-evolution turned on so the article is auto-critiqued, revised,
and lessons feed back into the next run:

```bash
russell --evolve "Critique-driven writing about LLM evals (2000 words)"
russell --skill-stats                          # see which skills improved
russell --list-lessons                         # see what Russell learned
```

### Python API

```python
from russell import Russell, AgentConfig

russell = Russell(AgentConfig(
    critic_revise=True,            # critique + revise after final
    distill_lessons=True,          # extract reusable craft rules
    auto_compile_overlay=True,     # rewrite prompt.overlay.md from lessons
    library_dir="~/papers",        # local PDF + notes library
))
print(russell.run("State of model evals in 2026, ~1800 words."))
```

See [examples/](examples/) for custom tools, streaming progress, paper
reading, local library search, and embedding the web UI inside another
Flask app.

### Web UI

```bash
russell-web --port 7860
# open http://127.0.0.1:7860
```

The UI loads available models from `/api/models`, streams progress over SSE,
exposes the evolution toggles, and ships a Lessons / Critique inspector.

---

## How it works

```
                                  ┌──────────────────┐
                  prompt.md  ─────►│ skills manifest │ ──► system prompt
                                  └────────┬─────────┘
                                           │
                  ┌──────────────────┐    JSON action     ┌────────────────┐
                  │  ReAct loop      │ ─────────────────► │  ToolRegistry  │
                  │ (russell.agent)  │ ◄───────────────── │  + Scratchpad  │
                  └────────┬─────────┘    observation     └────────────────┘
                           │ "final"
                           ▼
                ┌─────────────────────┐    Critic / Reviser / Lessons
                │   Markdown article  │ ──────────────────────────────┐
                └─────────────────────┘                               │
                                                                     ▼
                                              ┌────────────────────────┐
                                              │  ExperienceStore (DB)  │
                                              │  + prompt.overlay.md   │
                                              └────────────┬───────────┘
                                                           │ next run
                                                           ▼
                                                   stronger system prompt
```

The full design lives in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
For the skill system, see [docs/SKILLS.md](docs/SKILLS.md). For the
self-evolution loop, see [docs/EVOLUTION.md](docs/EVOLUTION.md).

---

## Built-in tools

| Tool | Skill | Purpose |
| --- | --- | --- |
| `search_web`        | research          | DuckDuckGo full-text search (uses `ddgs`, falls back to `duckduckgo_search`). |
| `fetch_url`         | research          | HTTP GET + boilerplate-stripped main text (`trafilatura`). |
| `search_academic`   | academic_reading  | arXiv search (sort: relevance / submitted / updated; category, year filters). |
| `arxiv_fetch`       | academic_reading  | Resolve a single arXiv id / URL to full metadata. |
| `read_pdf`          | academic_reading  | Extract text from any PDF (URL, arXiv id, or local path). Page-range aware. |
| `read_paper`        | academic_reading  | Convenience: search arXiv + auto-fetch top hit's text. |
| `read_pdf_visual`   | academic_reading  | Render PDF page(s) → image → vision LLM (`llava`, `qwen2.5vl`). |
| `local_kb_query`    | library           | TF search over your local PDF + Markdown library. |
| `list_library`      | library           | Enumerate every indexed document with title + page count. |
| `python_exec`       | tool_use          | Sandboxed (subprocess + 15 s) Python. |
| `save_note`         | synthesis         | Persist into the run-scoped `Scratchpad`. |
| `read_note`         | synthesis         | Retrieve from the scratchpad. |
| `cite`              | sourcing          | Append a `{claim, source_id, quote}` row. |

Add your own:

```python
from russell.tools import Tool, build_default_registry, Scratchpad

scratch = Scratchpad()
registry = build_default_registry(scratch)
registry.register(Tool(
    name="word_count",
    description="Count words and characters of a passage.",
    fn=lambda text: {"words": len(text.split()), "chars": len(text)},
    schema="(text: str)",
))
```

---

## Configuration

| Setting | Env var | CLI flag | Default |
| --- | --- | --- | --- |
| Model name | `RUSSELL_MODEL` | `--model` | `qwen3` |
| Vision model | `RUSSELL_VISION_MODEL` | `--vision-model` | `llava` |
| Ollama URL | `RUSSELL_OLLAMA_URL` | `--ollama-url` | `http://localhost:11434` |
| Library dir | `RUSSELL_LIBRARY_DIR` | `--library-dir` | _(none)_ |
| Library cache | `RUSSELL_LIBRARY_CACHE` | — | `~/.cache/russell/library/` |
| PDF download cache | — | — | `~/.cache/russell/pdfs/` |
| Memory DB | `RUSSELL_MEMORY_DB` | `--memory-db` | `~/.russell/memory.db` |
| Temperature | — | `--temperature` | `0.3` |
| Max ReAct steps | — | `--max-steps` | `24` |
| Output dir | — | `--output-dir` | `./output` |
| Disable autodiscovery | — | `--no-auto-select` | (off) |

### Self-evolution flags

| Flag | Effect |
| --- | --- |
| `--critic-revise`  | After `final`, run an editorial Critic pass and a Reviser pass. |
| `--distill-lessons`| Save generalisable craft rules (skill-tagged) to the lessons table. |
| `--auto-overlay`   | Recompile `prompt.overlay.md` after every run. |
| `--evolve`         | Shortcut for the three flags above. |
| `--list-skills`    | Print the skill manifest and exit. |
| `--skill-stats`    | Per-skill score trend over the recent critiques. |
| `--list-lessons`   | List learned lessons (skill, weight, text). |
| `--forget-lesson ID`| Remove one lesson by id. |
| `--compile-overlay`| Re-render `prompt.overlay.md` from the DB and exit. |

### Library flags

| Flag | Effect |
| --- | --- |
| `--library-dir DIR` | Tell Russell where your PDF + notes library lives. |
| `--index-library`   | Pre-warm the on-disk index (otherwise lazy on first query). |

---

## HTTP API (web mode)

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/`                          | GET    | SPA. |
| `/api/config`                | GET    | Default model, base URL, version, shutdown token. |
| `/api/models`                | GET    | Locally pulled models. |
| `/api/run`                   | POST   | Start a job. Body: `{topic, model?, max_steps?, critic_revise?, distill_lessons?, auto_overlay?}`. |
| `/api/stream/<id>`           | GET    | SSE: `step`, `done`, `error_evt` events. |
| `/api/cancel`                | POST   | Cancel the running job. |
| `/api/status`                | GET    | Current job's metadata. |
| `/api/lessons`               | GET    | List all learned lessons. |
| `/api/lessons/<id>`          | DELETE | Forget one lesson. |
| `/api/critique/<run_id>`     | GET    | Fetch the saved critique for a run. |
| `/api/overlay/compile`       | POST   | Recompile the prompt overlay. |
| `/api/shutdown`              | POST   | Token-protected graceful shutdown. |

> SSE event name is `error_evt` (not `error`) so it doesn't collide with
> `EventSource.onerror`.

---

## Auto-discovery

When Russell can't find the requested model locally, it picks the best
alternative from `ollama list` using a small scoring table:

```
qwen3moe : 100   deepseek : 85   mistral : 75   gemma : 65
qwen3    :  95   llama    : 80   qwen2   : 70   phi   : 55
```

Plus parameter-size bonuses (7B–32B sweet spot) and demotions for embedding /
vision / coder-only models. See
[russell/discovery.py](russell/discovery.py) for the full heuristic.

Disable with `--no-auto-select` (CLI) or `LLMConfig(auto_select=False)` (API).

---

## Development

```bash
pip install -e '.[dev,papers]'
python -m pytest tests/ -q          # 113 tests, no live LLM required
```

Project layout:

```
russell/                # package
├── __init__.py         # public API surface
├── agent.py            # ReAct loop, prompt assembly, cancellation, evolution pipeline
├── llm.py              # Ollama HTTP client (chat + stream)
├── discovery.py        # Local model auto-pick
├── tools.py            # ToolRegistry + 13 built-in tools + Scratchpad
├── skills.py           # Skill manifest (single source of truth)
├── critic.py           # Critic, Reviser, LessonExtractor, compile_overlay
├── memory.py           # ExperienceStore (SQLite, thread-safe)
├── papers.py           # arXiv + PDF reading (text + visual)
├── library.py          # Local PDF/Markdown library indexer + searcher
├── util.py             # extract_json, truncate_for_log
├── cli.py              # `russell` entrypoint
├── web.py              # `russell-web` Flask app + SSE
└── static/             # Single-page UI

docs/                   # ARCHITECTURE.md, SKILLS.md, EVOLUTION.md
examples/               # 8 runnable scripts (01_quickstart … 08_local_library)
tests/                  # pytest suite (no live LLM required)
prompt.md               # Aletheia 7-phase system prompt
prompt.overlay.md       # auto-generated, skill-grouped craft rules
```

---

## Troubleshooting

| Symptom | Likely cause / fix |
| --- | --- |
| `Failed to reach Ollama at …` | Run `ollama serve`. |
| `404 model "..." not found` (auto_select on) | Pull the model: `ollama pull qwen3:30b`. |
| `404 ...` (auto_select off) | Drop `--no-auto-select`, or pull the exact tag. |
| Deprecation warning about `duckduckgo_search` | `pip install ddgs`. |
| Web UI shows "(none)" in model picker | Ollama is reachable but no models pulled yet. |
| `read_pdf` returns `pypdf not installed` | `pip install -e '.[papers]'`. |
| `read_pdf_visual` returns `pymupdf not installed` | `pip install -e '.[papers]'`. |
| Vision call returns junk | Make sure `--vision-model` is actually a vision model (`llava`, `qwen2.5vl`). |
| `local_kb_query` says no library configured | Set `RUSSELL_LIBRARY_DIR=~/papers` or pass `--library-dir`. |
| `Segmentation fault: 11` on memory write | macOS Python 3.9 + SQLite bug — already worked around with thread-local connections; if it recurs, file an issue with your Python build. |
| Port already in use | `russell-web --port 7861`. |

---

## License

[MIT](LICENSE) © 2025–2026
