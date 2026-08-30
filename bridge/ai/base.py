"""Minimal interface shared by AI generation backends."""

from __future__ import annotations


class AIBackend:
    """Generate text from a prompt."""

    def generate(self, prompt: str) -> str:
        raise NotImplementedError
