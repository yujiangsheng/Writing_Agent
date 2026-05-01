"""Example 03 — stream live progress via the on_step hook.

Russell calls ``on_step(record)`` after every ReAct iteration. This example
prints a one-line summary per step so you can watch the agent's reasoning
live in your terminal — handy when you're tuning prompts or investigating a
slow run.
"""
from russell import Russell
from russell.agent import AgentConfig, StepRecord
from russell.util import truncate_for_log


def render_step(record: StepRecord) -> None:
    args = truncate_for_log(record.args, 80)
    obs = truncate_for_log(record.observation, 120)
    print(f"[{record.step:02d}] {record.action:<16} args={args}  →  {obs}")


def main() -> None:
    agent = Russell(
        config=AgentConfig(verbose=False, max_steps=24),
        on_step=render_step,
    )
    article = agent.run("写一篇 1200 字的短文，论证『写作工具的价值在于减少删改』。")
    print("\n--- ARTICLE ---\n")
    print(article)


if __name__ == "__main__":
    main()
