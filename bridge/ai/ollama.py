"""Ollama implementation of the AI backend interface."""

from __future__ import annotations

import json
from urllib.request import Request, urlopen

from .base import AIBackend


DEFAULT_MODEL = "gemma3:4b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_SECONDS = 8.0


class OllamaBackend(AIBackend):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)

        generated_text = result.get("response") if isinstance(result, dict) else None
        if not isinstance(generated_text, str) or not generated_text.strip():
            raise ValueError("Ollama response did not contain generated text")
        return generated_text.strip()
