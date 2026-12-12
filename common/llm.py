"""Tiny client for a local Ollama server, shared by both projects.

Why not an SDK: one HTTP endpoint is all we need, and keeping it explicit makes
the privacy guarantee easy to audit -- requests only go to a loopback host
unless the caller opts in with allow_remote=True.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "host.docker.internal"}


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str | None = None


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: dict[str, Any] = field(default_factory=dict)


class LLM(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = False, temperature: float = 0.0) -> ChatResult: ...


class LLMUnavailable(RuntimeError):
    pass


class OllamaLLM:
    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST,
                 timeout: float = 300.0, allow_remote: bool = False):
        hostname = urlparse(host).hostname or ""
        if hostname not in _LOCAL_HOSTS and not allow_remote:
            raise ValueError(
                f"Refusing non-local LLM host {host!r}: data must stay on this machine. "
                "Pass allow_remote=True to override.")
        self.model = model
        self.host = host.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0) -> ChatResult:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "30m",  # avoid reloading the model between demo requests
            "options": {"temperature": temperature},
        }
        if tools:
            body["tools"] = tools
        if json_mode:
            body["format"] = "json"
        try:
            r = self._client.post(f"{self.host}/api/chat", json=body)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMUnavailable(f"Ollama call failed: {e}") from e
        msg = r.json().get("message", {})
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(name=fn.get("name", ""), arguments=args, id=tc.get("id")))
        return ChatResult(content=strip_think(msg.get("content") or ""), tool_calls=calls, raw_message=msg)

    def is_up(self) -> bool:
        try:
            return self._client.get(f"{self.host}/api/tags", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json_loose(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences or leading prose."""
    text = strip_think(text).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
        if m:
            return json.loads(m.group(1))
        raise
