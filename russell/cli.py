"""Command-line entrypoint for Russell.

Examples
--------
::

    russell "2026 年本地 LLM 推理栈选型，约 3000 字"   # 一句话启动
    echo "你的专题" | russell --stdin                 # 从 stdin 读
    russell --list-models                            # 看本地有哪些模型
    russell -v --max-steps 32 --output-dir ./out "..." # 详细日志 + 落盘

Memory subcommands
------------------
::

    russell --history             # list recent runs (default 20)
    russell --rate 17 5 --notes "开头赞，引用丰富"   # rate run #17
    russell --memory-stats        # aggregate stats + tool usage
    russell --no-memory "..."     # disable the experience store this run

Run ``russell -h`` for the full option list.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .agent import AgentConfig, Russell
from .critic import compile_overlay, DEFAULT_OVERLAY_PATH
from .discovery import list_local_models, resolve_model
from .llm import LLMConfig
from .memory import ExperienceStore, default_db_path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="russell",
        description="Russell — expert-level writing agent powered by local LLMs.",
    )
    p.add_argument("topic", nargs="*", help="Writing topic / brief.")
    p.add_argument("--model", default=None,
                   help="Local LLM tag (default: $RUSSELL_MODEL or qwen3).")
    p.add_argument("--ollama-url", default=None,
                   help="Ollama base URL (default: http://localhost:11434).")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--vision-model", default=None,
                   help="Ollama vision model for read_pdf_visual "
                        "(e.g. qwen2.5vl:7b, llava:13b). "
                        "Default: $RUSSELL_VISION_MODEL or 'llava'.")
    p.add_argument("--library-dir", default=None,
                   help="Local document library root (PDFs + md/txt). "
                        "Default: $RUSSELL_LIBRARY_DIR. local_kb_query / "
                        "list_library tools search this folder.")
    p.add_argument("--index-library", action="store_true",
                   help="Pre-index the library directory and exit.")
    p.add_argument("--max-steps", type=int, default=24,
                   help="Max ReAct iterations before forcing a stop.")
    p.add_argument("--output-dir", default="./output",
                   help="Where to save the finished article. Use '' to disable.")
    p.add_argument("--prompt", default=None,
                   help="Override the path to prompt.md.")
    p.add_argument("--no-auto-select", action="store_true",
                   help="Disable autodiscovery; fail if the requested model is missing.")
    p.add_argument("--list-models", action="store_true",
                   help="List models discovered in local Ollama and exit.")
    p.add_argument("--memory-db", default=None,
                   help=f"Experience DB path (default: {default_db_path()}).")
    p.add_argument("--no-memory", action="store_true",
                   help="Disable the experience store for this invocation.")
    p.add_argument("--history", type=int, nargs="?", const=20, default=None,
                   metavar="N",
                   help="Show the last N runs from memory and exit (default 20).")
    p.add_argument("--rate", nargs=2, metavar=("RUN_ID", "SCORE"),
                   help="Set 1–5 rating for a past run, then exit. "
                        "Use --notes to attach a review.")
    p.add_argument("--notes", default=None,
                   help="Reviewer notes to store alongside --rate.")
    p.add_argument("--memory-stats", action="store_true",
                   help="Print aggregate memory stats and exit.")
    # ---- self-evolution flags ----
    p.add_argument("--critic-revise", action="store_true",
                   help="After `final`, run an editorial Critic→Reviser pass.")
    p.add_argument("--no-critic-revise", dest="critic_revise",
                   action="store_false",
                   help="Disable Critic→Reviser (default).")
    p.set_defaults(critic_revise=False)
    p.add_argument("--distill-lessons", action="store_true",
                   help="Distill craft lessons from each critique into the DB.")
    p.add_argument("--auto-overlay", action="store_true",
                   help="Recompile prompt.overlay.md from top lessons after each run.")
    p.add_argument("--evolve", action="store_true",
                   help="Shorthand: enable critic-revise + distill-lessons + auto-overlay.")
    p.add_argument("--overlay-path", default=None,
                   help=f"Override prompt overlay path (default: {DEFAULT_OVERLAY_PATH}). "
                        "Pass empty string to disable overlay loading.")
    p.add_argument("--compile-overlay", action="store_true",
                   help="Recompile prompt.overlay.md from memory and exit.")
    p.add_argument("--list-lessons", action="store_true",
                   help="List lessons learned (top weighted first) and exit.")
    p.add_argument("--list-skills", action="store_true",
                   help="Print Russell's skill manifest and exit.")
    p.add_argument("--skill-stats", action="store_true",
                   help="Show per-skill score trends from past critiques and exit.")
    p.add_argument("--forget-lesson", type=int, default=None, metavar="ID",
                   help="Delete a single lesson by id and exit.")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Stream Thought/Action/Observation to stderr.")
    p.add_argument("--stdin", action="store_true",
                   help="Read the topic from stdin instead of argv.")
    return p


def _resolve_topic(args: argparse.Namespace) -> str:
    """Pick the topic from argv or stdin, in that order.

    * If positional ``topic`` words are present **and** ``--stdin`` is not set,
      join them with spaces.
    * Otherwise read from stdin (showing a prompt if attached to a TTY).
    """
    if args.topic and not args.stdin:
        return " ".join(args.topic).strip()
    if sys.stdin.isatty():
        print("Enter your topic, then Ctrl-D:", file=sys.stderr)
    return sys.stdin.read().strip()


def _print_local_models(args: argparse.Namespace) -> int:
    """Implementation of ``--list-models``."""
    url = args.ollama_url or LLMConfig().base_url
    models = list_local_models(url)
    if not models:
        print(f"no models reachable at {url}", file=sys.stderr)
        return 1
    for m in sorted(models, key=lambda x: x.name):
        print(f"  {m.name:<28} family={m.family or '?':<10} "
              f"size={m.parameter_size or '?'}")
    chosen, reason = resolve_model(url, args.model,
                                   strict=args.no_auto_select)
    print(f"\nwould use → {chosen}  ({reason})")
    return 0


def _print_history(args: argparse.Namespace) -> int:
    """Implementation of ``--history [N]``."""
    with ExperienceStore(args.memory_db) as mem:
        rows = mem.recent(limit=args.history)
        if not rows:
            print("(no runs recorded yet)", file=sys.stderr)
            return 0
        for r in rows:
            stars = ("★" * r.rating) if r.rating else "—"
            topic = r.topic.replace("\n", " ")[:70]
            print(f"  #{r.id:<5} {r.started_at}  {r.status:<9} "
                  f"{stars:<5}  {topic}")
    return 0


def _rate_run(args: argparse.Namespace) -> int:
    """Implementation of ``--rate RUN_ID SCORE``."""
    try:
        run_id = int(args.rate[0])
        score = int(args.rate[1])
    except ValueError:
        print("error: --rate expects two integers (RUN_ID SCORE)", file=sys.stderr)
        return 2
    if not 1 <= score <= 5:
        print("error: SCORE must be in 1..5", file=sys.stderr)
        return 2
    with ExperienceStore(args.memory_db) as mem:
        if mem.get(run_id) is None:
            print(f"error: no such run #{run_id}", file=sys.stderr)
            return 1
        mem.rate(run_id, score, args.notes)
        print(f"recorded rating {score} for run #{run_id}", file=sys.stderr)
    return 0


def _print_memory_stats(args: argparse.Namespace) -> int:
    """Implementation of ``--memory-stats``."""
    with ExperienceStore(args.memory_db) as mem:
        s = mem.stats()
    avg = f"{s['avg_rating']:.2f}" if s["avg_rating"] is not None else "n/a"
    print(f"runs: {s['runs']}   rated: {s['rated']}   avg rating: {avg}")
    if s["tools"]:
        print("\ntool usage:")
        for t in s["tools"]:
            print(f"  {t['action']:<18} calls={t['calls']:<5} errors={t['errors']}")
    return 0


def _compile_overlay_cmd(args: argparse.Namespace) -> int:
    """Implementation of ``--compile-overlay``."""
    target = Path(args.overlay_path) if args.overlay_path else None
    with ExperienceStore(args.memory_db) as mem:
        path = compile_overlay(mem, path=target)
        n = len(mem.top_lessons(k=999))
    print(f"wrote {n} lesson(s) → {path}")
    return 0


def _list_lessons(args: argparse.Namespace) -> int:
    """Implementation of ``--list-lessons``."""
    with ExperienceStore(args.memory_db) as mem:
        lessons = mem.top_lessons(k=200)
    if not lessons:
        print("(no lessons learned yet)", file=sys.stderr)
        return 0
    for l in lessons:
        text = l["text"].replace("\n", " ")
        skill = l.get("skill") or "-"
        print(f"  #{l['id']:<5} ×{int(l['weight']):<3} [{skill:<17}] {text}")
    return 0


def _list_skills_cmd(args: argparse.Namespace) -> int:
    """Implementation of ``--list-skills``."""
    from .skills import SKILLS
    for s in SKILLS:
        tools = ", ".join(s.tools) if s.tools else "(none)"
        print(f"\n{s.name}  [{s.id}]")
        print(f"  {s.description}")
        print(f"  tools: {tools}")
        if s.success_criteria:
            print("  do:")
            for c in s.success_criteria:
                print(f"    • {c}")
        if s.failure_modes:
            print("  avoid:")
            for c in s.failure_modes:
                print(f"    • {c}")
    return 0


def _skill_stats_cmd(args: argparse.Namespace) -> int:
    """Implementation of ``--skill-stats``."""
    from .skills import find_skill
    with ExperienceStore(args.memory_db) as mem:
        rows = mem.skill_stats(recent=20)
    if not rows:
        print("(no skill scores recorded yet — run with --critic-revise first)",
              file=sys.stderr)
        return 0
    print(f"  {'skill':<18} {'n':>3} {'avg':>5} {'last':>5} {'min':>4} "
          f"{'max':>4} {'trend':>6}")
    for r in rows:
        s = find_skill(r["skill"])
        label = s.name if s else r["skill"]
        arrow = "↑" if r["trend"] > 0.1 else ("↓" if r["trend"] < -0.1 else "→")
        print(f"  {label[:18]:<18} {r['n']:>3} {r['avg']:>5} {r['last']:>5} "
              f"{r['min']:>4} {r['max']:>4} {arrow}{abs(r['trend']):>5}")
    return 0


def _forget_lesson(args: argparse.Namespace) -> int:
    """Implementation of ``--forget-lesson ID``."""
    with ExperienceStore(args.memory_db) as mem:
        ok = mem.forget_lesson(args.forget_lesson)
    if not ok:
        print(f"error: no such lesson #{args.forget_lesson}", file=sys.stderr)
        return 1
    print(f"forgot lesson #{args.forget_lesson}", file=sys.stderr)
    return 0


def _index_library_cmd(args: argparse.Namespace) -> int:
    """Implementation of ``--index-library``."""
    from . import library
    root = args.library_dir or library.default_library_dir()
    if not root:
        print("error: no library dir. Use --library-dir or set $RUSSELL_LIBRARY_DIR.",
              file=sys.stderr)
        return 2
    root = Path(root).expanduser()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2
    print(f"indexing {root} …", file=sys.stderr)
    docs = library.index_library(root)
    pdf_n = sum(1 for d in docs if d.kind == "pdf")
    txt_n = len(docs) - pdf_n
    pages = sum(len(d.pages) for d in docs)
    print(f"  {len(docs)} docs ({pdf_n} pdf, {txt_n} text), {pages} pages cached")
    return 0



def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.list_models:
        return _print_local_models(args)

    # ---- memory-only sub-modes ----
    if args.history is not None:
        return _print_history(args)
    if args.rate is not None:
        return _rate_run(args)
    if args.memory_stats:
        return _print_memory_stats(args)
    if args.compile_overlay:
        return _compile_overlay_cmd(args)
    if args.list_lessons:
        return _list_lessons(args)
    if args.list_skills:
        return _list_skills_cmd(args)
    if args.skill_stats:
        return _skill_stats_cmd(args)
    if args.forget_lesson is not None:
        return _forget_lesson(args)
    if args.index_library:
        return _index_library_cmd(args)

    topic = _resolve_topic(args)
    if not topic:
        print("error: empty topic", file=sys.stderr)
        return 2

    llm_cfg = LLMConfig(
        temperature=args.temperature,
        auto_select=not args.no_auto_select,
    )
    if args.model:
        llm_cfg.model = args.model
    if args.ollama_url:
        llm_cfg.base_url = args.ollama_url

    cfg = AgentConfig(
        max_steps=args.max_steps,
        verbose=args.verbose,
        output_dir=args.output_dir or None,
        prompt_path=args.prompt,
        llm=llm_cfg,
        critic_revise=args.critic_revise or args.evolve,
        distill_lessons=args.distill_lessons or args.evolve,
        auto_compile_overlay=args.auto_overlay or args.evolve,
        prompt_overlay_path=args.overlay_path,
        vision_model=args.vision_model,
        library_dir=args.library_dir,
    )

    memory = None if args.no_memory else ExperienceStore(args.memory_db)
    try:
        agent = Russell(config=cfg, memory=memory)
        article = agent.run(topic)
        if memory is not None and agent.run_id is not None and args.verbose:
            print(f"\n[russell] run #{agent.run_id} stored. "
                  f"Rate it later with: russell --rate {agent.run_id} <1-5>",
                  file=sys.stderr)
    finally:
        if memory is not None:
            memory.close()

    sys.stdout.write(article)
    if not article.endswith("\n"):
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
