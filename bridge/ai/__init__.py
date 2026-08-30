"""AI backend selection for the Warband bridge."""

from __future__ import annotations

import os

from .base import AIBackend
from .ollama import DEFAULT_MODEL as DEFAULT_OLLAMA_MODEL
from .ollama import DEFAULT_OLLAMA_URL, OllamaBackend
from .openrouter import DEFAULT_MODEL as DEFAULT_OPENROUTER_MODEL
from .openrouter import OpenRouterBackend


DEFAULT_BACKEND = "openrouter"


def create_backend_from_environment() -> AIBackend:
    backend_name = os.getenv("WARBAND_AI_BACKEND", DEFAULT_BACKEND).strip().lower()
    if backend_name == "openrouter":
        model = (
            os.getenv("WARBAND_AI_MODEL", DEFAULT_OPENROUTER_MODEL).strip()
            or DEFAULT_OPENROUTER_MODEL
        )
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        return OpenRouterBackend(api_key=api_key, model=model)

    if backend_name == "ollama":
        model = (
            os.getenv("WARBAND_AI_MODEL", DEFAULT_OLLAMA_MODEL).strip()
            or DEFAULT_OLLAMA_MODEL
        )
        base_url = (
            os.getenv("WARBAND_AI_OLLAMA_URL", DEFAULT_OLLAMA_URL).strip()
            or DEFAULT_OLLAMA_URL
        )
        return OllamaBackend(model=model, base_url=base_url)

    raise ValueError(f"Unsupported AI backend: {backend_name}")


__all__ = [
    "AIBackend",
    "OllamaBackend",
    "OpenRouterBackend",
    "create_backend_from_environment",
]
