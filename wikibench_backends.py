#!/usr/bin/env python3
"""
WikiBench LLM Backends
----------------------
Unified interface for local and hosted LLM providers.

Supported providers:
  - ollama            Local Ollama CLI (default)
  - openai            OpenAI Chat Completions API ($OPENAI_API_KEY)
  - groq              Groq OpenAI-compatible API ($GROQ_API_KEY)
  - openrouter        OpenRouter API ($OPENROUTER_API_KEY)
  - openai-compatible Generic OpenAI-compatible endpoint
                      ($WIKIBENCH_API_KEY / $WIKIBENCH_BASE_URL)

Configuration (environment variables):
  WIKIBENCH_PROVIDER       auto|ollama|openai|groq|openai-compatible
  OLLAMA_HOST              Ollama endpoint (passed through to CLI)
  OPENAI_API_KEY           OpenAI API key
  OPENAI_BASE_URL          Override OpenAI base URL
  OPENAI_MODEL             Default OpenAI model
  GROQ_API_KEY             Groq API key
  GROQ_BASE_URL            Override Groq base URL
  GROQ_MODEL               Default Groq model
  OPENROUTER_API_KEY       OpenRouter API key (https://openrouter.ai/keys)
  OPENROUTER_BASE_URL      Override OpenRouter base URL
  OPENROUTER_MODEL         Default OpenRouter model
  OPENROUTER_SITE_URL      Optional HTTP-Referer header for OpenRouter
  OPENROUTER_APP_NAME      Optional X-Title header (default: WikiBench)
  WIKIBENCH_API_KEY        API key for openai-compatible endpoint
  WIKIBENCH_BASE_URL       Base URL for openai-compatible endpoint
  WIKIBENCH_MODEL          Default model for openai-compatible endpoint
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

PROVIDER_CHOICES = [
    "auto",
    "ollama",
    "openai",
    "groq",
    "openrouter",
    "openai-compatible",
]

DEFAULT_MODELS = {
    "ollama": os.getenv("OLLAMA_MODEL", "llama3.1:latest"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    "openrouter": os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
    "openai-compatible": os.getenv("WIKIBENCH_MODEL", "default"),
}


class BackendError(RuntimeError):
    """Raised when an LLM backend cannot be configured or called."""


class LLMBackend:
    """Minimal interface: generate(prompt) -> raw text response."""

    provider = "unknown"
    model = ""

    def generate(self, prompt: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class OllamaBackend(LLMBackend):
    model: str = DEFAULT_MODELS["ollama"]
    provider: str = "ollama"

    def generate(self, prompt: str) -> str:
        if shutil.which("ollama") is None:
            raise BackendError(
                "The 'ollama' CLI was not found on PATH. Install Ollama or use another provider."
            )
        env = os.environ.copy()
        proc = subprocess.run(
            ["ollama", "run", self.model],
            input=prompt.encode("utf-8"),
            capture_output=True,
            env=env,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise BackendError(f"Ollama failed (exit {proc.returncode}): {err}")
        return proc.stdout.decode("utf-8", errors="ignore").strip()


@dataclass
class OpenAICompatibleBackend(LLMBackend):
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    provider: str = "openai-compatible"
    timeout: int = 120
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    extra_headers: Optional[Dict[str, str]] = None

    def generate(self, prompt: str) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.extra_headers:
            headers.update(self.extra_headers)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        except requests.RequestException as e:
            raise BackendError(f"{self.provider} request failed: {e}") from e
        if resp.status_code >= 400:
            raise BackendError(
                f"{self.provider} API error {resp.status_code}: {resp.text[:500]}"
            )
        try:
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except (ValueError, KeyError, IndexError) as e:
            raise BackendError(f"Unexpected {self.provider} response: {resp.text[:500]}") from e


def detect_providers() -> Dict[str, bool]:
    """Return which providers appear to be configured in the current environment."""
    return {
        "ollama": shutil.which("ollama") is not None or bool(os.getenv("OLLAMA_HOST")),
        "openai": bool(os.getenv("OPENAI_API_KEY")),
        "groq": bool(os.getenv("GROQ_API_KEY")),
        "openrouter": bool(os.getenv("OPENROUTER_API_KEY")),
        "openai-compatible": bool(os.getenv("WIKIBENCH_API_KEY") and os.getenv("WIKIBENCH_BASE_URL")),
    }


def available_providers() -> list[str]:
    return [name for name, ok in detect_providers().items() if ok]


def _split_model_prefix(model: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Support 'openai:gpt-4o-mini' and 'groq:model' shorthand."""
    if not model or ":" not in model:
        return None, model
    prefix, rest = model.split(":", 1)
    if prefix.lower() in ("openai", "groq", "openrouter", "openai-compatible"):
        return prefix.lower(), rest
    return None, model


def resolve_provider(provider: Optional[str] = None, model: Optional[str] = None) -> str:
    """Choose a provider from explicit flag, env var, model prefix, or availability."""
    if provider and provider != "auto":
        return provider

    env_provider = os.getenv("WIKIBENCH_PROVIDER", "").strip().lower()
    if env_provider and env_provider != "auto":
        return env_provider

    prefix, _ = _split_model_prefix(model)
    if prefix:
        return prefix

    detected = detect_providers()
    # OpenRouter model IDs have the form provider/model (e.g. openai/gpt-4o-mini).
    if model and "/" in model and detected.get("openrouter"):
        return "openrouter"
    if detected.get("ollama"):
        return "ollama"
    for name in ("openai", "groq", "openrouter", "openai-compatible"):
        if detected.get(name):
            return name
    raise BackendError(
        "No LLM provider available. Install Ollama, set OPENAI_API_KEY/GROQ_API_KEY, "
        "or pass --provider."
    )


def get_backend(provider: Optional[str] = "auto", model: Optional[str] = None) -> LLMBackend:
    """Instantiate a backend for the resolved provider."""
    prefix, unprefixed_model = _split_model_prefix(model)
    resolved = resolve_provider(provider or prefix, model)
    model = unprefixed_model or DEFAULT_MODELS.get(resolved, "")

    if resolved == "ollama":
        if not model:
            model = DEFAULT_MODELS["ollama"]
        return OllamaBackend(model=model)

    if resolved == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise BackendError("OPENAI_API_KEY is not set.")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return OpenAICompatibleBackend(
            model=model or DEFAULT_MODELS["openai"],
            api_key=api_key,
            base_url=base_url,
            provider="openai",
        )

    if resolved == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise BackendError("GROQ_API_KEY is not set.")
        base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        return OpenAICompatibleBackend(
            model=model or DEFAULT_MODELS["groq"],
            api_key=api_key,
            base_url=base_url,
            provider="groq",
        )

    if resolved == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise BackendError("OPENROUTER_API_KEY is not set.")
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        headers = {
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "WikiBench"),
        }
        site_url = os.getenv("OPENROUTER_SITE_URL")
        if site_url:
            headers["HTTP-Referer"] = site_url
        return OpenAICompatibleBackend(
            model=model or DEFAULT_MODELS["openrouter"],
            api_key=api_key,
            base_url=base_url,
            provider="openrouter",
            extra_headers=headers,
        )

    if resolved == "openai-compatible":
        api_key = os.getenv("WIKIBENCH_API_KEY")
        base_url = os.getenv("WIKIBENCH_BASE_URL")
        if not api_key or not base_url:
            raise BackendError(
                "openai-compatible requires WIKIBENCH_API_KEY and WIKIBENCH_BASE_URL."
            )
        return OpenAICompatibleBackend(
            model=model or DEFAULT_MODELS["openai-compatible"],
            api_key=api_key,
            base_url=base_url,
            provider="openai-compatible",
        )

    raise BackendError(f"Unknown provider: {resolved!r}")


def list_openrouter_models(api_key: Optional[str] = None) -> list[dict]:
    """Fetch the public OpenRouter model catalogue (requires an OpenRouter key)."""
    api_key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise BackendError("OPENROUTER_API_KEY is not set.")
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    try:
        resp = requests.get(
            base_url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json().get("data", [])
    except requests.RequestException as e:
        raise BackendError(f"Failed to list OpenRouter models: {e}") from e
