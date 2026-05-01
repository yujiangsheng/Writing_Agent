"""Auto-discovery of locally available LLMs.

Russell prefers to use whatever the user already has pulled rather than failing
when a hard-coded default (`qwen3`) isn't present. This module queries the
Ollama HTTP API, scores the available models against a preference table, and
returns the best match.

Heuristic (highest score wins):

* family preference   — qwen3 > deepseek > llama > mistral > qwen2.5 > others
* parameter sweet-spot — 7B–32B chat models score best (4B…70B usable)
* role filter         — embedding / vision / coder-only models are demoted
* explicit hint       — if the requested name appears as substring, big bonus
* exact match         — the requested name verbatim wins outright
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional

import requests


@dataclass
class ModelInfo:
    name: str            # e.g. "qwen3:30b"
    family: str          # e.g. "qwen3moe"
    parameter_size: str  # e.g. "30.5B"
    size_bytes: int


# --- preference tables ----------------------------------------------------
# Ordered by descending preference. First match wins.
FAMILY_PREFERENCE = [
    ("qwen3moe",   100),
    ("qwen3",       95),
    ("deepseek",    85),
    ("llama",       80),
    ("mistral",     75),
    ("qwen2",       70),
    ("gemma",       65),
    ("phi",         55),
]

# Substrings in the *name* that disqualify a model for general writing.
NAME_DEMOTIONS = {
    "embed":  -200,   # embedding-only models cannot chat
    "embedding": -200,
    "vision": -50,    # multimodal models work but waste capacity for text-only
    "vl":     -50,
    "coder":  -30,    # code-focused → weaker prose
    "code":   -30,
    "guard":  -150,   # safety classifiers
}


def _params_to_billions(text: str) -> Optional[float]:
    if not text:
        return None
    m = re.match(r"\s*([\d.]+)\s*([BMK])", text, re.IGNORECASE)
    if not m:
        return None
    n = float(m.group(1))
    unit = m.group(2).upper()
    return n if unit == "B" else (n / 1000 if unit == "M" else n / 1_000_000)


def _size_score(b: Optional[float]) -> int:
    """Sweet spot 7–32B; smaller and larger are penalised but not disqualified."""
    if b is None:
        return 0
    if 7 <= b <= 32:
        return 30
    if 4 <= b < 7:
        return 20
    if 32 < b <= 70:
        return 15
    if 1 <= b < 4:
        return 5
    return -10  # < 1B is too tiny for an essay


def _family_score(family: str, name: str) -> int:
    needle = f"{family} {name}".lower()
    for key, score in FAMILY_PREFERENCE:
        if key in needle:
            return score
    return 10


def _name_demotion(name: str) -> int:
    low = name.lower()
    return sum(score for sub, score in NAME_DEMOTIONS.items() if sub in low)


def score_model(m: ModelInfo, hint: Optional[str] = None) -> int:
    if hint and m.name == hint:
        return 10_000  # exact match always wins
    s = _family_score(m.family, m.name)
    s += _size_score(_params_to_billions(m.parameter_size))
    s += _name_demotion(m.name)
    if hint:
        h = hint.lower()
        if h and h in m.name.lower():
            s += 500
    return s


# --- discovery ------------------------------------------------------------
def list_local_models(base_url: str, timeout: int = 5) -> List[ModelInfo]:
    """Query Ollama for installed models. Returns [] if Ollama is unreachable."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
    except requests.RequestException:
        return []
    data = r.json() or {}
    out: List[ModelInfo] = []
    for entry in data.get("models", []):
        details = entry.get("details", {}) or {}
        out.append(ModelInfo(
            name=entry.get("name") or entry.get("model", ""),
            family=details.get("family", ""),
            parameter_size=details.get("parameter_size", ""),
            size_bytes=int(entry.get("size", 0) or 0),
        ))
    return [m for m in out if m.name]


def pick_best_model(base_url: str, hint: Optional[str] = None) -> Optional[ModelInfo]:
    """Return the highest-scoring locally available model, or None."""
    models = list_local_models(base_url)
    if not models:
        return None
    ranked = sorted(models, key=lambda m: score_model(m, hint), reverse=True)
    best = ranked[0]
    if score_model(best, hint) <= 0:
        return None
    return best


def resolve_model(base_url: str,
                  requested: Optional[str] = None,
                  *,
                  strict: bool = False) -> tuple[str, str]:
    """Decide which model to use.

    Returns (model_name, reason). When the requested model is present locally,
    use it as-is. Otherwise pick the best alternative and explain why.

    If `strict` is True, never substitute — return the requested name unchanged
    (the caller will get a clean 404 from Ollama if it's missing).
    """
    requested = requested or os.environ.get("RUSSELL_MODEL") or "qwen3"
    models = list_local_models(base_url)
    names = {m.name for m in models}

    if requested in names:
        return requested, f"requested model `{requested}` is installed"

    # try `requested` as a prefix (e.g. user said `qwen3`, has `qwen3:30b`)
    prefix_matches = [m for m in models if m.name.startswith(requested + ":")]
    if prefix_matches:
        prefix_matches.sort(key=lambda m: score_model(m, requested), reverse=True)
        chosen = prefix_matches[0]
        return chosen.name, (
            f"requested `{requested}` resolved to local tag `{chosen.name}`"
        )

    if strict or not models:
        return requested, (
            f"requested `{requested}` not found locally"
            + (" and discovery is strict" if strict else " and no local models available")
        )

    best = pick_best_model(base_url, hint=requested)
    if best is None:
        return requested, f"no suitable local model found; keeping `{requested}`"
    return best.name, (
        f"requested `{requested}` not installed; auto-selected `{best.name}` "
        f"(family={best.family or '?'}, size={best.parameter_size or '?'})"
    )
