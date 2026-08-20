"""The only module that communicates with Ollama."""

from __future__ import annotations

from typing import Any

import requests

from src.config import settings


class OllamaError(RuntimeError):
    """Raised when Ollama is unavailable or returns an invalid response."""


class OllamaClient:
    """Small HTTP client so the rest of the application is model-provider agnostic."""

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 120) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout

    def health_check(self) -> bool:
        """Return whether the Ollama service responds."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.ok
        except requests.RequestException:
            return False

    def model_available(self) -> bool:
        """Check that the configured model is listed by Ollama."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            models = response.json().get("models", [])
            return any(item.get("name") == self.model or item.get("name", "").startswith(f"{self.model}:") for item in models)
        except (requests.RequestException, ValueError, AttributeError):
            return False

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Generate text with the configured Ollama model."""
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        body: dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False}
        if system:
            body["system"] = system
        try:
            response = requests.post(f"{self.base_url}/api/generate", json=body, timeout=self.timeout)
            response.raise_for_status()
            result = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise OllamaError(f"Ollama generation failed: {exc}") from exc
        text = result.get("response") if isinstance(result, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise OllamaError("Ollama returned no response text")
        return text.strip()