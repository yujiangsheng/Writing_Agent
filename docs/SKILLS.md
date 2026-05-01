# Russell — Skills

Russell exposes its capabilities as eight **named skills** rather than a flat
list of tools. The single source of truth is
[../russell/skills.py](../russell/skills.py); add a `Skill` to the `SKILLS`
tuple there and it automatically appears in:

- the system prompt manifest,
- the Critic's scoring rubric,
- the lesson tags,
- the prompt overlay's section headings,
- `russell --list-skills` and `russell --skill-stats`.

---

## Why skills?

A flat list of 13 tools tells the model what it *can* call. It does **not**
tell the model what *good work* looks like or which tool to reach for in
which situation. Skills add three things:

1. **Self-description.** Each skill carries a name, a description, the tools
   it depends on, success criteria, and failure modes — all rendered into
   the system prompt. This reduces wrong-tool-for-the-job mistakes.
2. **A shared rubric for the Critic.** The Critic scores each skill 1–10
   and tags every issue with a skill id. Generic "needs more depth"
   complaints become attributable: "this is an `accuracy` failure" or
   "this is a `voice` failure".
3. **A coordinate system for self-evolution.** Lessons are stored *per
   skill*, so the prompt overlay can be grouped by competency. You can see
   exactly which skills Russell is currently trying to improve.

---

## The eight skills

| id                  | name                       | depends on                                                                  |
| ------------------- | -------------------------- | --------------------------------------------------------------------------- |
| `research`          | Open-web research          | `search_web`, `fetch_url`                                                   |
| `academic_reading`  | Academic paper reading     | `search_academic`, `arxiv_fetch`, `read_pdf`, `read_paper`, `read_pdf_visual` |
| `library`           | Local library reading      | `local_kb_query`, `list_library`, `read_pdf`                                |
| `sourcing`          | Citation discipline        | `cite`                                                                      |
| `synthesis`         | Synthesis & structure      | `save_note`, `read_note`                                                    |
| `voice`             | Voice & prose craft        | _(no tools — pure craft)_                                                    |
| `accuracy`          | Factual accuracy           | `fetch_url`, `read_pdf`, `local_kb_query`                                   |
| `tool_use`          | Tool selection & efficiency | `python_exec`                                                               |

Run `russell --list-skills` to see the full success-criteria and
failure-mode lists for each one.

---

## Anatomy of a `Skill`

```python
@dataclass(frozen=True)
class Skill:
    id:                str           # stable identifier, used in DB rows
    name:              str           # short human label
    description:       str           # what the skill does — shown in prompt
    tools:             Tuple[str, ...]
    success_criteria:  Tuple[str, ...]
    failure_modes:     Tuple[str, ...]
```

### Adding a new skill

```python
# russell/skills.py
SKILLS = (
    # ... existing skills ...
    Skill(
        id="data_viz",
        name="Inline data visualisation",
        description="Translate raw numbers into compact ASCII tables or "
                    "Mermaid diagrams when text alone would underwhelm.",
        tools=("python_exec",),
        success_criteria=(
            "Tables align numerically and have a clear header row.",
            "Diagrams stay under 12 nodes — anything more belongs in a figure.",
        ),
        failure_modes=(
            "Pasting raw JSON dumps as 'data'.",
            "Building an ASCII chart that a screen reader can't parse.",
        ),
    ),
)
```

That's it. No other file needs editing — the new skill flows into the prompt,
the Critic's rubric, the lesson schema, and the CLI automatically.

To map a legacy or model-invented category onto the new skill, extend
`_CATEGORY_ALIASES` in the same file.

---

## How skills appear in the prompt

`render_skill_manifest()` produces something like:

```
## Your skills

You are evaluated on these named competencies. Use the matching tools
deliberately:

- **Open-web research** (`research`) — Find authoritative sources …
  - Tools: `search_web`, `fetch_url`
  - Do: Search queries are specific (named entities, dates, numbers); …
  - Avoid: Vague single-keyword searches that return generic SEO pages; …
- **Academic paper reading** (`academic_reading`) — …
```

This block is injected between the base `prompt.md` and the auto-generated
`prompt.overlay.md` on every run.

---

## How skills feed the Critic

`render_critic_skill_rubric()` produces a compact form (id + description
only) and prepends it to the Critic's system prompt. The Critic then
returns:

```json
{
  "overall_score": 7,
  "scores": {
    "research": 8, "academic_reading": 6, "library": 9,
    "sourcing": 4, "synthesis": 8, "voice": 7,
    "accuracy": 6, "tool_use": 9
  },
  "issues": [
    { "category": "sourcing", "severity": "high",
      "where": "section 3", "problem": "...", "fix": "..." }
  ],
  "summary": "..."
}
```

`category` must be a canonical skill id; legacy values
(`structure`/`evidence`/`voice`/`accuracy`) are silently mapped via
`skill_for_category()`.

---

## Per-skill score history

Every critique writes one row per skill into the `skill_scores` table. View
trends with:

```bash
russell --skill-stats
```

Sample output:

```
  skill              n   avg  last  min  max  trend
  Open-web research  6   7.5    8    5    9   ↑ 0.50
  Citation disc..    6   5.2    7    3    7   ↑ 1.20
  Voice & prose…     6   8.0    8    7    9   →  0.00
```

Trend = (avg of the recent half) − (avg of the older half) over the most
recent 20 critiques. `↑` ≥ 0.1, `↓` ≤ −0.1, otherwise `→`.

---

## See also

- [ARCHITECTURE.md](ARCHITECTURE.md) — module map and ReAct loop
- [EVOLUTION.md](EVOLUTION.md) — Critic / Reviser / overlay lifecycle
