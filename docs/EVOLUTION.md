# Russell — Self-evolution

Russell can improve itself in three layered, fully-local loops:

1. **Per-run revision** — the Critic reviews the article, the Reviser fixes
   it, the user gets the better version.
2. **Per-run learning** — the LessonExtractor distills the critique into
   skill-tagged, generalisable craft rules.
3. **Cross-run propagation** — `compile_overlay` re-renders
   `prompt.overlay.md` from the lesson DB; the next run sees a stronger
   system prompt.

Nothing is silent: every artefact is either in `~/.russell/memory.db`
(inspect with `sqlite3`) or on disk in `prompt.overlay.md` (a normal text
file you can edit or delete).

---

## Turning it on

| What you want                                         | Flag(s)                                          |
| ----------------------------------------------------- | ------------------------------------------------ |
| Critique + revise this run only                       | `--critic-revise`                                |
| Also save lessons for future runs                     | `--critic-revise --distill-lessons`              |
| Also propagate them into the next prompt              | `--critic-revise --distill-lessons --auto-overlay` |
| All three (recommended)                               | `--evolve`                                       |

Or in Python:

```python
from russell import Russell, AgentConfig

russell = Russell(AgentConfig(
    critic_revise=True,
    distill_lessons=True,
    auto_compile_overlay=True,
))
```

---

## The pipeline

```mermaid
flowchart LR
    A[final article] --> B[Critic]
    B --> C{has issues?}
    C -- yes --> D[Reviser]
    D --> R[revised article → user]
    C -- no  --> R
    B --> S[skill_scores ← per-skill 1..10]
    B -- distill_lessons --> L[LessonExtractor]
    L --> M[ExperienceStore.add_lessons]
    M -- auto_compile_overlay --> O[compile_overlay → prompt.overlay.md]
    O -. next run .-> P[stronger system prompt]
```

### 1. `Critic.review(topic, article) → CritiqueReport`

A separate LLM pass with a strict-JSON instruction. The report shape:

```python
@dataclass
class CritiqueReport:
    overall_score:  int            # 1..10
    scores:         dict[str, int] # skill_id → 1..10
    issues:         list[dict]     # [{category, severity, where, problem, fix}]
    summary:        str
    raw:            dict           # unparsed model output
```

Issues whose `category` isn't a canonical skill id get auto-mapped via
`skill_for_category()`. Severity is `low` / `medium` / `high`.

### 2. `Reviser.revise(topic, article, critique) → str`

Single-shot rewrite with the original brief, the editor's verdict, and the
issue list. If the critique has no issues, the article is returned
unchanged.

### 3. `LessonExtractor.distill(critique) → list[{"skill", "text"}]`

Strict prompt: 0–5 generalisable lessons, imperative voice, ≤ 25 words,
**topic-agnostic** (no "LLM", no "sourdough"). Each lesson is tagged with a
skill id from `russell.skills.SKILL_IDS`.

### 4. `ExperienceStore.add_lessons(lessons, source_run=...)`

- New text → insert with `weight=1.0`.
- Duplicate text → `weight += 1.0`, `last_seen` updated, `skill` refreshed.

So lessons that recur across critiques accumulate weight and float to the
top of `top_lessons()`.

### 5. `ExperienceStore.record_skill_scores(run_id, scores)`

One row per skill in the `skill_scores` table. Drives `russell --skill-stats`.

### 6. `compile_overlay(memory) → prompt.overlay.md`

Top-`k` lessons (default 12) grouped by skill into Markdown sections. The
overlay is an additive section appended to `prompt.md` on the next run —
not a replacement.

---

## What gets persisted

```
~/.russell/memory.db
├── runs           # one row per run
├── tool_calls     # every tool dispatch
├── critiques      # one row per critiqued run
├── lessons        # generalisable craft rules (UNIQUE on text)
└── skill_scores   # per-skill 1..10 per critique

repo/prompt.overlay.md
└── ### <Skill name>
    - Lesson text  _(reinforced ×N)_
    - ...
```

Inspect manually:

```bash
sqlite3 ~/.russell/memory.db \
  "SELECT skill, weight, text FROM lessons ORDER BY weight DESC LIMIT 10"
```

---

## CLI playbook

```bash
# Day 1 — write something with the loop on
russell --evolve "State of model evals in 2026, ~1800 words"

# After a few runs — see what you've learned
russell --list-lessons
russell --skill-stats

# Disagree with a lesson?
russell --forget-lesson 17

# Recompile the overlay manually (e.g. after pruning lessons)
russell --compile-overlay
cat prompt.overlay.md
```

---

## Safety properties

- The only files written outside the user's chosen output directory are
  `~/.russell/memory.db` and `prompt.overlay.md` in the repo. Both can be
  deleted at any time without breaking Russell — they are caches, not
  state.
- The Reviser only edits text. It never re-runs tools, never spends new
  tokens on research, never reaches the network.
- The LessonExtractor's prompt explicitly forbids topic-specific text;
  short / overly long output is silently dropped.
- The overlay is a normal Markdown file. If you don't like what's in it,
  edit it — your edits survive until the next overlay recompile.

---

## See also

- [ARCHITECTURE.md](ARCHITECTURE.md) — module map and ReAct loop
- [SKILLS.md](SKILLS.md) — the skill manifest powering the rubric
