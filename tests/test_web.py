"""Tests for russell.web — endpoint smoke tests with the test client.

Avoids live Ollama by patching `list_local_models` and `resolve_model`.
"""
from unittest.mock import patch

import pytest

from russell import discovery, web
from russell.web import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.testing = True
    with app.test_client() as c:
        yield c


def _stub_models():
    return [discovery.ModelInfo("qwen3:30b", "qwen3moe", "30B", 1)]


def test_index_serves_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"<html" in r.data.lower() or b"<!doctype" in r.data.lower()


def test_api_config_returns_expected_keys(client):
    with patch.object(web, "list_local_models", return_value=_stub_models()), \
         patch.object(web, "resolve_model", return_value=("qwen3:30b", "stub")):
        r = client.get("/api/config")
    assert r.status_code == 200
    body = r.get_json()
    for key in ("model", "resolved_model", "ollama_url", "max_steps",
                "shutdown_token", "auto_select"):
        assert key in body


def test_api_models_lists_local_models(client):
    with patch.object(web, "list_local_models", return_value=_stub_models()):
        r = client.get("/api/models")
    assert r.status_code == 200
    body = r.get_json()
    assert body["models"][0]["name"] == "qwen3:30b"


def test_api_run_rejects_empty_topic(client):
    r = client.post("/api/run", json={"topic": ""})
    assert r.status_code == 400


def test_api_status_when_idle(client):
    r = client.get("/api/status")
    # Endpoint may return 200 with no current job, or 404; accept either as
    # long as it doesn't blow up.
    assert r.status_code in (200, 204, 404)
