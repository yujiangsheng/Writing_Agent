"""Example 01 — minimum viable Russell invocation.

Runs the agent with default config and prints the article to stdout.
"""
from russell import Russell


def main() -> None:
    topic = "为什么 2026 年的内容创作者应该投资本地 LLM 推理栈？约 1500 字。"
    article = Russell().run(topic)
    print(article)


if __name__ == "__main__":
    main()
