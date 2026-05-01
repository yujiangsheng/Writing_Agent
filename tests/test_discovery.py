"""Tests for russell.discovery scoring & resolution helpers.

These tests exercise the pure scoring functions directly (no network), and
mock `list_local_models` to test `resolve_model`.
"""
from unittest.mock import patch

from russell import discovery
from russell.discovery import (
    ModelInfo, _params_to_billions, _size_score, score_model,
    pick_best_model, resolve_model,
)


def test_params_to_billions():
    assert _params_to_billions("7B") == 7
    assert _params_to_billions("30.5B") == 30.5
    assert _params_to_billions("500M") == 0.5
    assert _params_to_billions("") is None
    assert _params_to_billions("garbage") is None


def test_size_score_sweet_spot():
    assert _size_score(13) == 30      # 7..32 sweet spot
    assert _size_score(5) == 20        # mid-small
    assert _size_score(70) == 15       # large
    assert _size_score(0.5) == -10     # too tiny


def test_score_exact_match_dominates():
    m = ModelInfo("phi:1b", "phi", "1B", 0)
    # exact name match overrides poor family/size
    assert score_model(m, hint="phi:1b") == 10_000


def test_score_demotes_embedding_models():
    base = ModelInfo("qwen3-embed:8b", "qwen3", "8B", 0)
    # qwen3 family + sweet-spot size, but embedding -200
    assert score_model(base) < 0


def test_pick_best_prefers_qwen3_over_phi():
    models = [
        ModelInfo("phi3:3.8b", "phi", "3.8B", 0),
        ModelInfo("qwen3:30b", "qwen3moe", "30B", 0),
    ]
    with patch.object(discovery, "list_local_models", return_value=models):
        best = pick_best_model("http://x")
    assert best is not None and best.name == "qwen3:30b"


def test_pick_best_returns_none_when_no_models():
    with patch.object(discovery, "list_local_models", return_value=[]):
        assert pick_best_model("http://x") is None


def test_resolve_exact_local_match():
    models = [ModelInfo("qwen3:30b", "qwen3moe", "30B", 0)]
    with patch.object(discovery, "list_local_models", return_value=models):
        name, reason = resolve_model("http://x", "qwen3:30b")
    assert name == "qwen3:30b"
    assert "installed" in reason


def test_resolve_prefix_completion():
    """`qwen3` should auto-complete to the locally pulled `qwen3:30b`."""
    models = [ModelInfo("qwen3:30b", "qwen3moe", "30B", 0)]
    with patch.object(discovery, "list_local_models", return_value=models):
        name, reason = resolve_model("http://x", "qwen3")
    assert name == "qwen3:30b"
    assert "resolved" in reason


def test_resolve_falls_back_to_best_alternative():
    models = [ModelInfo("llama3:8b", "llama", "8B", 0)]
    with patch.object(discovery, "list_local_models", return_value=models):
        name, reason = resolve_model("http://x", "qwen3")
    assert name == "llama3:8b"
    assert "auto-selected" in reason


def test_resolve_strict_mode_does_not_substitute():
    models = [ModelInfo("llama3:8b", "llama", "8B", 0)]
    with patch.object(discovery, "list_local_models", return_value=models):
        name, reason = resolve_model("http://x", "qwen3", strict=True)
    assert name == "qwen3"
    assert "strict" in reason
