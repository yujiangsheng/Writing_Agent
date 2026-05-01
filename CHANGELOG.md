# Changelog

All notable changes to this project will be documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

# Changelog

All notable changes to this project will be documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] — Skills as a first-class concept

### Added
- **Skill manifest** (`russell.skills`): single source of truth for the eight
  competencies Russell is evaluated on (`research`, `academic_reading`,
  `library`, `sourcing`, `synthesis`, `voice`, `accuracy`, `tool_use`).
  Rendered into the system prompt and the Critic's rubric.
- **Per-skill critique:** Critic now scores each skill 1–10 and tags every
  issue with a canonical skill id. Legacy categories
  (`structure`/`evidence`/`voice`/`accuracy`) auto-map onto skills.
- **Skill-tagged lessons:** `LessonExtractor.distill()` now returns
  `{"skill", "text"}` dicts. `ExperienceStore.add_lessons()` accepts both the
  new shape and bare strings (legacy → `synthesis` bucket).
- **`skill_scores` table** + `record_skill_scores`, `skill_stats(recent=)` —
  per-skill aggregate trends over the most-recent critiques.
- **Skill-grouped overlay:** `compile_overlay()` writes one
  `### <Skill name>` section per skill in `prompt.overlay.md`.
- **CLI:** `--list-skills`, `--skill-stats`. `--list-lessons` now shows the
  skill tag.
- **Docs:** new [docs/SKILLS.md](docs/SKILLS.md) and
  [docs/EVOLUTION.md](docs/EVOLUTION.md); rewritten
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and `README.md`.
- **Tests:** new `tests/test_skills.py` (10 tests). Total: 113 passing.

### Migration
- Existing memory DBs are auto-migrated: `lessons` gains a `skill` column
  defaulting to `synthesis`, plus a new `skill_scores` table.

## [0.3.0] — Local library reading

### Added
- **`russell.library`** — index a folder of mixed PDFs / Markdown / text
  into an on-disk JSON cache (sha1 of path+size+mtime), TF-style search with
  title bonus and per-page snippets.
- **`local_kb_query` rewritten** on top of the library; new `list_library`
  tool added to the default registry.
- **CLI:** `--library-dir PATH`, `--index-library`. New env var
  `RUSSELL_LIBRARY_DIR`.
- **Example:** `examples/08_local_library.py` (synthesise 2 PDFs + 1 md →
  index → search → list).

## [0.2.0] — Paper reading + self-evolution

### Added — paper reading
- **`russell.papers`**: `arxiv_search` (sort, category, year filters),
  `arxiv_fetch`, `download_pdf` (idempotent cache),
  `extract_pdf_text` (page-range aware, via `pypdf`),
  `render_pdf_pages` (PyMuPDF → base64 PNG),
  `describe_pdf_visual` (vision-LLM via Ollama `/api/chat`).
- **New tools:** `arxiv_fetch`, `read_pdf`, `read_paper`, `read_pdf_visual`.
- **Examples:** `examples/07_paper_reading.py`.

### Added — self-evolution
- **`russell.critic`**: `Critic` + `Reviser` + `LessonExtractor` +
  `compile_overlay`. After `final`, optionally run a critique → revision →
  lesson distillation pipeline; lessons accumulate in SQLite and feed back
  into the system prompt via `prompt.overlay.md`.
- **`russell.memory`** gained `critiques` and `lessons` tables, plus
  `save_critique`, `add_lessons`, `top_lessons`, `forget_lesson`.
- **CLI:** `--critic-revise`, `--distill-lessons`, `--auto-overlay`,
  `--evolve` (shortcut), `--overlay-path`, `--compile-overlay`,
  `--list-lessons`, `--forget-lesson ID`.
- **Web UI:** evolution checkboxes; Lessons modal; Critique modal on the
  rating bar.
- **Examples:** `examples/06_evolution.py`.

### Changed
- Tool stats are now sliding-window (last 20 calls per tool) to prevent old
  failures from dominating future tool selection.

## [0.1.0] — Initial release

### Added
- **Russell agent** (`russell.agent.Russell`): a ReAct loop driven by a local
  Ollama model. Loads the Aletheia 7-phase workflow from `prompt.md`,
  enforces a JSON action protocol, and supports cooperative cancellation via
  `threading.Event` and per-step `on_step` callbacks.
- **Tool registry** (`russell.tools`): pluggable `Tool` dataclass, ordered
  `ToolRegistry`, and a per-run `Scratchpad` for cross-step state. Default
  registry exposes 8 tools: `search_web`, `fetch_url`, `search_academic`,
  `local_kb_query`, `python_exec`, `save_note`, `read_note`, `cite`.
- **JSON parser** (`russell.util.extract_json`): tolerant of markdown fences,
  surrounding prose, escaped quotes, and braces inside string literals.
- **Local LLM client** (`russell.llm.OllamaClient`): minimal HTTP wrapper with
  optional streaming and lazy model resolution.
- **Auto-discovery** (`russell.discovery`): scores locally pulled models and
  rewrites a missing `qwen3` → the best available tag (e.g. `qwen3:30b`).
  Family preference table, parameter-size sweet-spot, demotions for
  embedding/vision/coder variants.
- **CLI** (`russell` command): topic on argv or stdin, `--list-models`,
  `--no-auto-select`, output-dir saving, verbose tracing.
- **Web UI** (`russell-web` command): Flask app with SSE streaming, single-page
  vanilla-JS frontend, model picker, cancel + token-protected shutdown.
- **Examples** under `examples/`: quickstart, custom tools, streaming
  progress, and embedding the web UI inside another Flask app.
- **Architecture docs** at `docs/ARCHITECTURE.md`.
- **Test suite** under `tests/` (34 tests, no live LLM required).

### Compatibility notes
- DuckDuckGo client: tries the new `ddgs` package first, falls back to the
  deprecated `duckduckgo_search`.
- SSE event name is `error_evt` (not `error`) to avoid clashing with
  `EventSource.onerror`.
- `python_exec` runs in a separate process with a 15-second wall-clock
  timeout. It is **not** a security sandbox — run in a container if you
  expose Russell to untrusted prompts.
