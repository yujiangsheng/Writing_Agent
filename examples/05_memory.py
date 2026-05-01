"""Example 05 — self-evolving Russell with the persistent ExperienceStore.

Walks through the full feedback loop:

1. Create a fresh in-memory experience DB (so the example is self-contained).
2. Seed it with a few past runs + ratings (simulating real usage history).
3. Ask Russell to write on a *similar* topic — the agent's system prompt
   automatically gains a "## 过往经验" section recalling the highest- and
   lowest-rated prior runs.
4. After the run completes, rate it; future runs on related topics will see
   *this* run as part of their few-shot context.

In real life you'd persist the DB at ``~/.russell/memory.db`` (the default)
and rate runs from the CLI (``russell --rate ID SCORE``) or web UI.
"""
import tempfile

from russell import ExperienceStore, Russell
from russell.agent import AgentConfig


def seed(store: ExperienceStore) -> None:
    """Pretend we've used Russell a few times already."""
    rid = store.start_run("local LLM inference stack 2026", "qwen3:30b")
    store.finish_run(
        rid, status="done",
        article="Local LLM stacks in 2026 hinge on three choices: serving "
                "engine (Ollama vs vLLM), quantisation, and memory budget. "
                "The best opening grounds the reader in a concrete cost.",
    )
    store.rate(rid, 5, notes="strong opening with a concrete number; cited 3 sources")

    rid = store.start_run("buying guide for local LLM hardware", "qwen3:30b")
    store.finish_run(
        rid, status="done",
        article="When buying hardware for LLMs you should think about VRAM "
                "and memory bandwidth and many other things…",
    )
    store.rate(rid, 2, notes="vague hedging, no benchmarks, no citations")


def main() -> None:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    store = ExperienceStore(db_path)
    seed(store)

    topic = "Should engineering managers self-host LLMs in 2026? ~800 words."
    print(">>> few-shot section that will be injected this run:\n")
    print(store.render_few_shot(topic))
    print("\n>>> running Russell with memory attached…\n")

    agent = Russell(
        config=AgentConfig(verbose=True, max_steps=20),
        memory=store,
    )
    article = agent.run(topic)
    print("\n--- ARTICLE ---\n")
    print(article)

    if agent.run_id is not None:
        # In real use, ask the human; here we hard-code 4 stars.
        store.rate(agent.run_id, 4, notes="good structure but weak conclusion")
        print(f"\n[example] rated run #{agent.run_id} as 4 stars in {db_path}")


if __name__ == "__main__":
    main()
