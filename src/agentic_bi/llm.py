"""Thin wrapper around the Anthropic Python SDK.

Every agent calls Claude through `ClaudeLLM.call`, so model, effort, refusal
fallbacks and token accounting live in one place. Tests inject a stub with the
same `call` signature, so the graph runs without credentials.
"""
from __future__ import annotations

import json
from typing import Any, Protocol

import anthropic

MODEL = "claude-opus-5-5"


class LLMRefusal(RuntimeError):
    pass


class LLM(Protocol):
    def call(self, *, system: str, messages: list, tools: list | None = None,
             effort: str = "medium", json_schema: dict | None = None,
             max_tokens: int = 16000) -> Any: ...


class ClaudeLLM:
    def __init__(self, model: str = MODEL, client: anthropic.Anthropic | None = None):
        # Credentials come from the environment: ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def call(self, *, system, messages, tools=None, effort="medium", json_schema=None, max_tokens=16000):
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": effort},
            # On a policy decline the API re-runs the request on a fallback model it picks.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if tools:
            kwargs["tools"] = tools
        if json_schema:
            kwargs["output_config"]["format"] = {"type": "json_schema", "schema": json_schema}
        response = self.client.beta.messages.create(**kwargs)
        self.usage["calls"] += 1
        self.usage["input_tokens"] += response.usage.input_tokens
        self.usage["output_tokens"] += response.usage.output_tokens
        if response.stop_reason == "refusal":
            raise LLMRefusal(getattr(response.stop_details, "explanation", None) or "Request declined")
        return response


def make_llm():
    """Pick the backend: LLM_PROVIDER=gemini|claude, else Gemini when a Google key is set, else Claude."""
    import os
    from pathlib import Path
    env_file = Path(__file__).resolve().parents[2] / ".env"   # optional KEY=value file, never committed
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    if provider == "gemini" or (not provider and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))):
        from .gemini_llm import GeminiLLM
        return GeminiLLM()
    return ClaudeLLM()


def text_of(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text")


def json_of(response) -> dict:
    """With output_config.format the first text block is valid JSON."""
    return json.loads(text_of(response))
