"""Google Gemini backend with the same `call` interface as ClaudeLLM.

The graph speaks one message format (system prompt, user/assistant turns, tool_use /
tool_result blocks). This adapter translates it to the google-genai SDK and back, so
agents and tests do not depend on the provider.

Gemini thinking models sign their tool calls ("thought signatures"); they must be sent
back unchanged. We therefore keep the raw model `Content` of every assistant turn and
replay it as is.
"""
from __future__ import annotations

import os
import time
import uuid
from types import SimpleNamespace as NS

from google import genai
from google.genai import errors, types

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
_EFFORT_TO_LEVEL = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}


class Blocks(list):
    """List of normalized content blocks that also carries the raw Gemini Content."""
    raw: types.Content | None = None


class GeminiLLM:
    def __init__(self, model: str = DEFAULT_MODEL, client: genai.Client | None = None, max_retries: int = 6):
        # Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment.
        self.client = client or genai.Client()
        self.model = model
        self.max_retries = max_retries
        self.use_thinking_level = True
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    # ------------------------------------------------------------ translation
    @staticmethod
    def _tool_names(messages) -> dict[str, str]:
        names = {}
        for m in messages:
            if m["role"] == "assistant" and isinstance(m["content"], list):
                for b in m["content"]:
                    if getattr(b, "type", None) == "tool_use":
                        names[b.id] = b.name
        return names

    def _contents(self, messages) -> list[types.Content]:
        names = self._tool_names(messages)
        out = []
        for m in messages:
            c = m["content"]
            if m["role"] == "assistant":
                if isinstance(c, Blocks) and c.raw is not None:
                    out.append(c.raw)
                else:
                    text = c if isinstance(c, str) else "".join(getattr(b, "text", "") for b in c)
                    out.append(types.Content(role="model", parts=[types.Part.from_text(text=text)]))
            elif isinstance(c, str):
                out.append(types.Content(role="user", parts=[types.Part.from_text(text=c)]))
            else:  # list of tool_result dicts
                parts = []
                for r in c:
                    key = "error" if r.get("is_error") else "result"
                    parts.append(types.Part.from_function_response(
                        name=names.get(r["tool_use_id"], "unknown"), response={key: r["content"]}, id=r["tool_use_id"]))
                out.append(types.Content(role="user", parts=parts))
        return out

    @staticmethod
    def _tools(tools) -> list[types.Tool]:
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["input_schema"]) for t in tools]
        return [types.Tool(function_declarations=decls)]

    # ------------------------------------------------------------------- call
    def call(self, *, system, messages, tools=None, effort="medium", json_schema=None, max_tokens=16000):
        cfg = dict(system_instruction=system, max_output_tokens=max_tokens,
                   automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        if tools:
            cfg["tools"] = self._tools(tools)
        if json_schema:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = json_schema
        if self.use_thinking_level and effort in _EFFORT_TO_LEVEL:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=_EFFORT_TO_LEVEL[effort])
        contents = self._contents(messages)

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=contents, config=types.GenerateContentConfig(**cfg))
                break
            except errors.ClientError as e:
                if e.code == 400 and "thinking" in str(e).lower() and "thinking_config" in cfg:
                    # Model without thinking levels: retry once without them, and remember.
                    self.use_thinking_level = False
                    cfg.pop("thinking_config")
                    continue
                if e.code == 429 and "per day" in str(e).lower():
                    raise  # daily quota: waiting a minute will not help
                if e.code == 429 and attempt < self.max_retries:  # per-minute rate limit
                    time.sleep(min(60, 8 * (attempt + 1)))
                    continue
                raise
            except errors.ServerError:
                if attempt < self.max_retries:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise

        self.usage["calls"] += 1
        um = resp.usage_metadata
        if um:
            self.usage["input_tokens"] += um.prompt_token_count or 0
            self.usage["output_tokens"] += (um.candidates_token_count or 0) + (um.thoughts_token_count or 0)

        cand = resp.candidates[0] if resp.candidates else None
        blocks = Blocks()
        blocks.raw = cand.content if cand else None
        for p in (cand.content.parts if cand and cand.content and cand.content.parts else []):
            if p.function_call:
                fc = p.function_call
                blocks.append(NS(type="tool_use", id=fc.id or f"call_{uuid.uuid4().hex[:8]}",
                                 name=fc.name, input=dict(fc.args or {})))
            elif p.text and not p.thought:
                blocks.append(NS(type="text", text=p.text))
        # If Gemini returned calls without ids, write our ids into the raw content so replies match.
        if blocks.raw is not None:
            calls = [b for b in blocks if b.type == "tool_use"]
            raw_calls = [p for p in blocks.raw.parts or [] if p.function_call]
            for b, p in zip(calls, raw_calls):
                if not p.function_call.id:
                    p.function_call.id = b.id
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
        return NS(content=blocks, stop_reason=stop,
                  usage=NS(input_tokens=(um.prompt_token_count or 0) if um else 0,
                           output_tokens=(um.candidates_token_count or 0) if um else 0))
