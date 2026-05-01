# Russell — Architecture

Russell is a small ReAct-style writing agent on top of a local Ollama LLM.
The design priorities, in order, are:

1. **Reproducibility** — fully local; no cloud calls; deterministic-ish runs.
2. **Auditability** — every Thought / Action / Observation is recorded; every
   critique and lesson lives in a SQLite file you can `SELECT *` from.
3. **Extensibility** — tools, prompts, the LLM client, and the skill set are
   all pluggable.
4. **Robustness to small models** — the JSON action protocol forgives prose
   wrapping, fences, and stray characters.
5. **Self-improvement that ships** — every run can produce a critique, a
   revised article, and skill-tagged lessons that propagate forward.

---

## Module map

```
russell/
├── __init__.py    # Public surface: Russell, ExperienceStore, Critic, ...
├── agent.py       # ReAct loop, prompt assembly, cancellation, evolution glue
├── llm.py         # Ollama HTTP client (chat + stream)
├── discovery.py   # Score & auto-pick the best locally installed model
├── tools.py       # ToolRegistry + 13 built-in tools + Scratchpad
├── skills.py      # Skill manifest (single source of truth)
├── critic.py      # Critic, Reviser, LessonExtractor, compile_overlay
├── memory.py      # ExperienceStore (SQLite, thread-safe)
├── papers.py      # arXiv search + PDF reading (text + visual)
├── library.py     # Local PDF/Markdown library: scan, index, search
├── util.py        # extract_json, truncate_for_log
├── cli.py         # `russell` command-line entrypoint
├── web.py         # Flask server + JobManager + SSE streaming
└── static/        # Single-page UI (vanilla JS)
```

External entrypoints:

- `prompt.md`         — the Aletheia system prompt + 7-phase workflow.
- `prompt.overlay.md` — auto-generated, skill-grouped craft rules; appended
  to the system prompt on every run.
- `pyproject.toml`    — registers two console scripts: `russell`, `russell-web`.

---

## ReAct loop

```mermaid
flowchart TD
    A[User topic] --> B[System prompt + skills + overlay + ReAct protocol]
    B --> C{LLM call}
    C --> D[extract_json]
    D -- bad JSON --> R[Reprompt with format reminder]
    R --> C
    D -- action != final --> E[Tool dispatch]
    E --> F[Observation back to LLM]
    F --> C
    D -- action == final --> G[Article body]
    G -- critic_revise on --> H[Critic → CritiqueReport]
    H --> I[Reviser → revised article]
    H -- distill_lessons on --> J[LessonExtractor → DB]
    J -- auto_overlay on --> K[compile_overlay → prompt.overlay.md]
    G -- critic_revise off --> Z[Return article]
    I --> Z
```

Per-iteration responsibilities live in `Russell.run` in
[../russell/agent.py](../russell/agent.py). Cancellation is bounded to one
in-flight LLM call (see [Cancellation](#cancellation) below).

---

## JSON action protocol

Every model turn must begin with one JSON object of one of these shapes:

```json
{"thought": "...", "action": "<tool>", "args": { ... }}
```

```json
{"thought": "...", "action": "final", "content": "<full markdown article>"}
```

The parser ([../russell/util.py](../russell/util.py) `extract_json`) is
forgiving:

1. Strips ` ```json ` / ` ``` ` fences.
2. Tries the whole string as JSON.
3. Falls back to scanning for the first balanced top-level `{...}` block,
   honouring string literals so an embedded `}` inside a string doesn't
   break parsing.

When parsing fails, the loop reprompts the model with a brief reminder rather
than giving up.

---

## Tool registry

Tools are registered with metadata:

```python
Tool(name, description, fn, schema)
```

The registry is **insertion-ordered** — order influences what the LLM tries
first, so put the safest / most-useful tools at the top. The default factory
(`build_default_registry` in [../russell/tools.py](../russell/tools.py))
wires 13 tools across three reading modes (web, arXiv, local library) plus
note-taking, citation, and an opt-in Python sandbox.

Each tool is also annotated implicitly via the **skill manifest**
([../russell/skills.py](../russell/skills.py)) — see [SKILLS.md](SKILLS.md)
for which tool belongs to which skill.

Add your own tools at runtime — see
[../examples/02_custom_tools.py](../examples/02_custom_tools.py).

### Tool-stat tracking

`ToolRegistry` keeps a sliding window of the **last 20 calls per tool**
(configurable via `HISTORY_WINDOW`). Old failures decay out, so a flaky tool
that recovers isn't penalised forever. Stats are exposed via
`ToolRegistry.stats()`.

### Sandbox caveat

`python_exec` only isolates Python state and bounds wall-clock time. It does
**not** restrict filesystem or network access. When exposing Russell to
untrusted prompts, run the whole agent in a container.

---

## Skill system

Russell exposes its capabilities to itself (and to the user) as **named
skills** rather than a flat tool list. The single source of truth is
[../russell/skills.py](../russell/skills.py).

| Skill id            | Tools                                                         |
| ------------------- | ------------------------------------------------------------- |
| `research`          | `search_web`, `fetch_url`                                     |
| `academic_reading`  | `search_academic`, `arxiv_fetch`, `read_pdf`, `read_paper`, `read_pdf_visual` |
| `library`           | `local_kb_query`, `list_library`, `read_pdf`                  |
| `sourcing`          | `cite`                                                        |
| `synthesis`         | `save_note`, `read_note`                                      |
| `voice`             | _(no tools — pure craft)_                                     |
| `accuracy`          | `fetch_url`, `read_pdf`, `local_kb_query`                     |
| `tool_use`          | `python_exec`                                                 |

Each `Skill` carries an id, name, description, tool list, success criteria,
and failure modes. The full design rationale is in [SKILLS.md](SKILLS.md).

---

## Self-evolution loop

When `AgentConfig.critic_revise` is true, after the agent emits `final` the
following pipeline runs:

1. **`Critic.review(topic, article)`** → `CritiqueReport` with per-skill
   1–10 scores, a list of `{category=skill_id, severity, where, problem, fix}`
   issues, and a one-paragraph editorial summary.
2. **`Reviser.revise(topic, article, critique)`** → revised article that
   addresses every medium- and high-severity issue. The revised version is
   what's returned to the user.
3. **(if `distill_lessons`)** `LessonExtractor.distill(critique)` →
   `[{"skill", "text"}]` of generalisable, topic-agnostic craft rules.
4. **`ExperienceStore.add_lessons(...)`** dedups + bumps weights.
5. **`ExperienceStore.record_skill_scores(...)`** persists the per-skill
   scores for `--skill-stats`.
6. **(if `auto_compile_overlay`)** `compile_overlay(memory)` re-renders
   `prompt.overlay.md`, grouping lessons by skill. The overlay is appended
   to the system prompt on the next run.

Full design notes are in [EVOLUTION.md](EVOLUTION.md).

---

## Discovery & model resolution

Default model name in [../russell/llm.py](../russell/llm.py) is `qwen3`. Most
installations don't have that exact tag — they have `qwen3:30b` or similar.
[../russell/discovery.py](../russell/discovery.py) resolves the requested name
against `GET /api/tags`:

1. **Exact match** — return as-is.
2. **Prefix match** — `qwen3` → first tag starting with `qwen3:`.
3. **Family preference** — score table `qwen3moe:100, qwen3:95, deepseek:85,
   llama:80, mistral:75, qwen2:70, gemma:65, phi:55`.
4. **Demotions** — names containing `embed`, `vision`, `coder` lose 200 pts
   (unsuitable for general writing).
5. **Parameter sweet-spot** — 7B–32B chat models score best.

Set `LLMConfig.auto_select=False` (CLI: `--no-auto-select`) to disable.

---

## Memory layer

[../russell/memory.py](../russell/memory.py) is SQLite-only and stores at
`~/.russell/memory.db` by default (override via `RUSSELL_MEMORY_DB`).

Tables:

| Table          | Purpose                                                   |
| -------------- | --------------------------------------------------------- |
| `runs`         | One row per `Russell.run()` invocation (topic, model, status, article, rating, notes). |
| `tool_calls`   | Every tool dispatch: action, args, ok / error.            |
| `critiques`    | One row per critiqued run: overall score + issues blob.    |
| `lessons`      | Distilled craft rules: text (UNIQUE), `skill`, weight, source run. |
| `skill_scores` | Per-skill 1–10 scores from each critique (for trend stats). |

### Thread safety

Python 3.9 + macOS SQLite **segfaults** when a single connection is shared
across threads. `ExperienceStore` uses **thread-local connections** via
`threading.local()` and enables `journal_mode=WAL` so writers don't block
readers. Retries are bounded by `busy_timeout=5000`.

### Schema migration

The constructor calls `_migrate(c)` which adds the `skill` column to
`lessons` if missing — older 0.2.0 databases survive an upgrade transparently.

---

## Library layer

[../russell/library.py](../russell/library.py) indexes a folder of mixed
PDFs / Markdown / text into per-document JSON files in
`~/.cache/russell/library/`. Cache key = `sha1(path + size + mtime)[:20]`,
so edits invalidate cleanly.

- `scan_library(root)`        — list `Document`s without extracting text.
- `index_library(root)`       — extract text (idempotent, cached).
- `search_library(query, …)`  — TF score + title bonus + per-page snippet
  excerpting; returns `[{path, title, kind, score, pages, total_pages}]`.

Wired into the agent as the `local_kb_query` and `list_library` tools.

---

## Paper-reading layer

[../russell/papers.py](../russell/papers.py) is a thin set of helpers around
`arxiv` (Python package), `pypdf`, and `PyMuPDF (fitz)`:

- `arxiv_search`        — sort by relevance / submitted / updated, optional
  category & year filters.
- `arxiv_fetch`         — full metadata for one arXiv id or URL.
- `download_pdf`        — idempotent disk cache (`~/.cache/russell/pdfs/`).
- `extract_pdf_text`    — text-only, page-range aware (`pages='1-3,5,9-'`).
- `render_pdf_pages`    — pages → base64 PNG (PyMuPDF).
- `describe_pdf_visual` — render + send to Ollama vision model via `/api/chat`.

Wired into the agent as the `search_academic`, `arxiv_fetch`, `read_pdf`,
`read_paper`, and `read_pdf_visual` tools.

---

## Web layer

[../russell/web.py](../russell/web.py) exposes a Flask app:

| Endpoint                  | Method | Purpose                                                      |
| ------------------------- | ------ | ------------------------------------------------------------ |
| `/`                       | GET    | Serves the SPA (`static/index.html`).                        |
| `/api/config`             | GET    | Default model, base URL, version, shutdown token.             |
| `/api/models`             | GET    | List of locally pulled models + recommended.                  |
| `/api/run`                | POST   | Start a job. Body includes evolution toggles.                 |
| `/api/stream/<id>`        | GET    | SSE stream of `step` / `done` / `error_evt` events.           |
| `/api/cancel`             | POST   | Cancel the running job.                                       |
| `/api/status`             | GET    | Current job's metadata (no content).                          |
| `/api/lessons`            | GET    | List learned lessons.                                         |
| `/api/lessons/<id>`       | DELETE | Forget one lesson.                                            |
| `/api/critique/<run_id>`  | GET    | Fetch the saved critique for a run.                           |
| `/api/overlay/compile`    | POST   | Recompile `prompt.overlay.md`.                                |
| `/api/shutdown`           | POST   | Token-protected graceful shutdown.                            |

The `JobManager` allows **one job at a time** (the agent is stateful per
run), keeping the local UX predictable. SSE event name is `error_evt`,
not `error`, because `EventSource` reserves `error` for transport failures.

---

## Cancellation

`Russell.cancel_event` is a `threading.Event`. The loop checks it:

- before every LLM call,
- immediately after every LLM call,
- before processing each observation.

So cancellation is bounded to one in-flight LLM call.

---

## Concurrency notes

- The agent itself is **not** re-entrant — keep one `Russell` instance per
  job thread.
- `ExperienceStore` *is* thread-safe (one connection per thread).
- `ToolRegistry` mutates per-tool stats; concurrent reads are fine, but
  registering new tools after `Russell.run()` is racy by design.
