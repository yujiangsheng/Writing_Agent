"""Local LLM client for Russell.

A minimal HTTP wrapper around the `Ollama <https://ollama.com>`_ chat API.
Russell deliberately does not depend on any heavyweight LLM SDK so the agent
can be embedded in scripts, notebooks and small services without surprises.

Usage
-----
    from russell.llm import OllamaClient, LLMConfig
    cli = OllamaClient(LLMConfig(model="qwen3:30b", temperature=0.2))
    print(cli.chat([{"role": "user", "content": "ping"}]))

Auto-discovery
--------------
The first call to :meth:`OllamaClient.chat` (or the explicit
:meth:`ensure_model`) checks which models are actually installed and rewrites
``config.model`` to the best available candidate. Disable by setting
``LLMConfig.auto_select = False``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import requests

from .discovery import resolve_model


__all__ = ["LLMConfig", "OllamaClient"]


@dataclass
class LLMConfig:
    """Configuration for :class:`OllamaClient`.

    All fields can be overridden via environment variables:
    ``RUSSELL_MODEL`` and ``RUSSELL_OLLAMA_URL``.
    """
    model: str = os.environ.get("RUSSELL_MODEL", "qwen3")
    base_url: str = os.environ.get("RUSSELL_OLLAMA_URL", "http://localhost:11434")
    temperature: float = 0.3
    top_p: float = 0.9
    num_ctx: int = 8192          # context window passed to Ollama
    timeout: int = 600           # seconds; long for big models on CPU
    auto_select: bool = True     # fall back to any locally installed model
    extra_options: Dict = field(default_factory=dict)


class OllamaClient:
    """Lightweight client for the Ollama HTTP API."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        # Populated by :meth:`ensure_model` for inspection by the caller.
        self.resolution_reason: Optional[str] = None
        self._resolved = False

    # ------------------------------------------------------------------
    # Model resolution
    # ------------------------------------------------------------------
    def ensure_model(self) -> str:
        """Resolve ``config.model`` against the models actually installed.

        Runs at most once per client. When ``auto_select`` is False, the
        requested name is kept verbatim (a 404 from ``/api/chat`` will then
        surface naturally).
        """
        if self._resolved:
            return self.config.model
        chosen, reason = resolve_model(
            self.config.base_url,
            self.config.model,
            strict=not self.config.auto_select,
        )
        if chosen != self.config.model:
            self.config.model = chosen
        self.resolution_reason = reason
        self._resolved = True
        return chosen

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def chat(self, messages: List[Dict[str, str]],
             stop: Optional[List[str]] = None) -> str:
        """Single-shot chat completion. Returns the assistant text."""
        self.ensure_model()
        payload = self._build_payload(messages, stream=False, stop=stop)
        url = f"{self.config.base_url.rstrip('/')}/api/chat"
        try:
            r = requests.post(url, json=payload, timeout=self.config.timeout)
            r.raise_for_status()
        except requests.RequestException as e:
            raise RuntimeError(self._unreachable_message(e)) from e
        data = r.json()
        return data.get("message", {}).get("content", "")

    def stream_chat(self, messages: List[Dict[str, str]]) -> Iterable[str]:
        """Yield content fragments as Ollama streams them."""
        self.ensure_model()
        payload = self._build_payload(messages, stream=True)
        url = f"{self.config.base_url.rstrip('/')}/api/chat"
        with requests.post(
            url, json=payload, stream=True, timeout=self.config.timeout
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if chunk.get("done"):
                    break

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _build_payload(self, messages: List[Dict[str, str]], *,
                       stream: bool,
                       stop: Optional[List[str]] = None) -> Dict:
        options = {
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "num_ctx": self.config.num_ctx,
            **self.config.extra_options,
        }
        if stop:
            options["stop"] = stop
        return {
            "model": self.config.model,
            "messages": messages,
            "stream": stream,
            "options": options,
        }

    def _unreachable_message(self, exc: Exception) -> str:
        return (
            f"Failed to reach Ollama at {self.config.base_url}: {exc}. "
            "Is `ollama serve` running and the model pulled "
            f"(`ollama pull {self.config.model}`)?"
        )
