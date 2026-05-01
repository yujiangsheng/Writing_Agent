"""Example 02 — register a custom tool.

Adds a deterministic `word_count` tool the agent can call to verify length
constraints, and a stub `house_style` tool that returns the user's preferred
voice. Together they show how to:

* extend the default tool registry without rewriting it from scratch,
* expose pure-Python helpers (no network, no LLM),
* make tools that read from / write to your own application state.
"""
from russell import Russell
from russell.agent import AgentConfig
from russell.tools import Scratchpad, Tool, build_default_registry


HOUSE_STYLE = {
    "voice": "thoughtful, lightly conversational, citation-friendly",
    "forbidden_words": ["leverage", "synergy", "delve"],
    "target_audience": "engineering managers at series-B startups",
}


def word_count(text: str) -> dict:
    return {"words": len(text.split()), "chars": len(text)}


def house_style() -> dict:
    return HOUSE_STYLE


def main() -> None:
    scratch = Scratchpad()
    registry = build_default_registry(scratch)
    registry.register(Tool(
        name="word_count",
        schema="(text: str)",
        description="Count words and characters of a passage.",
        fn=word_count,
    ))
    registry.register(Tool(
        name="house_style",
        schema="()",
        description="Return the publication's house style guide as JSON.",
        fn=house_style,
    ))

    agent = Russell(
        config=AgentConfig(verbose=True, max_steps=20),
        tool_registry=registry,
    )
    article = agent.run(
        "Write a 600-word memo for engineering managers about whether to "
        "self-host LLMs in 2026. Use the house_style tool first."
    )
    print(article)


if __name__ == "__main__":
    main()
