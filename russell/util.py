"""Tiny utilities shared across Russell modules."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional


__all__ = ["extract_json", "truncate_for_log"]


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from a string.

    Local LLMs love to wrap JSON in markdown fences or surround it with prose.
    This parser is forgiving:

    1. Strip an opening ``\u0060\u0060\u0060json`` / ``\u0060\u0060\u0060`` fence if present.
    2. Try the whole string with :func:`json.loads`.
    3. Fall back to scanning for the first balanced ``{...}`` block, properly
       skipping braces inside string literals.

    Returns the decoded ``dict`` or ``None`` if no valid JSON object is found.
    """
    text = text.strip()
    if text.startswith("```"):
        # Strip leading ``` or ```json and trailing ``` fences.
        nl = text.find("\n")
        if nl != -1:
            text = text[nl + 1:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    # Fast path — sometimes the model behaves and returns pure JSON.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Slow path — scan for the first balanced top-level object.
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                blob = text[start:i + 1]
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    start = -1
    return None


def truncate_for_log(obj: Any, n: int = 500) -> str:
    """Render an arbitrary Python object as a short log-friendly string."""
    s = json.dumps(obj, ensure_ascii=False, default=str) \
        if not isinstance(obj, str) else obj
    return s if len(s) <= n else s[:n] + f" …<+{len(s) - n} chars>"
