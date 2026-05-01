# Russell Examples

Each script is self-contained and runnable from the repo root. They assume
a local Ollama daemon at `http://localhost:11434` with at least one chat
model pulled (e.g. `ollama pull qwen3:30b`). Examples 07 and 08 also need
the optional PDF dependencies — install once with:

```bash
pip install -e '.[papers]'
```

| File | What it shows |
| --- | --- |
| [01_quickstart.py](01_quickstart.py)        | The minimum viable invocation. |
| [02_custom_tools.py](02_custom_tools.py)    | Register a custom tool the agent can call. |
| [03_streaming_progress.py](03_streaming_progress.py) | Tap the `on_step` hook to render live progress. |
| [04_web_embed.py](04_web_embed.py)          | Mount Russell's web UI as a Flask blueprint inside another app. |
| [05_memory.py](05_memory.py)                | Persistent experience store + few-shot recall. |
| [06_evolution.py](06_evolution.py)          | Critic + Reviser + lesson distillation + auto overlay. |
| [07_paper_reading.py](07_paper_reading.py)  | arXiv search, PDF text extraction, vision-LLM page reading. |
| [08_local_library.py](08_local_library.py)  | Synthesise a tiny PDF + Markdown library, index, search. |
| [09_skills.py](09_skills.py)                | Inspect the skill manifest and add a new skill at runtime. |

Run any of them with:

```bash
python examples/01_quickstart.py
```

## Suggested reading order

If you're new, walk through them in order — each example layers on top of
the previous one's concepts:

1. **01** introduces `Russell.run()`.
2. **02** shows how the tool registry is pluggable.
3. **03** demonstrates the `on_step` callback you'd use for any UI.
4. **04** is the bridge to running Russell behind your own Flask app.
5. **05** persists runs and gives the agent memory of past topics.
6. **06** adds the critique → revision → lesson loop on top of memory.
7. **07** turns Russell into an arXiv-aware reader (text + figures).
8. **08** points Russell at your own folder of PDFs.

## What you don't need to read

The examples deliberately skip:

- **Skills.** They're auto-injected into the system prompt — no setup needed.
  See [docs/SKILLS.md](../docs/SKILLS.md) for the manifest.
- **Auto-discovery.** Russell picks the best Ollama model for you. Override
  with `LLMConfig(model=..., auto_select=False)` if you want to pin one.
- **Cancellation.** `Russell.cancel_event.set()` from any thread; the loop
  picks it up before the next LLM call.
