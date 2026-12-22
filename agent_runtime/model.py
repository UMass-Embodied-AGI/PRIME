from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .protocol import dumps


@dataclass
class ModelReply:
    message: dict[str, Any]
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None


class ModelHTTPError(RuntimeError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class ModelRequestError(RuntimeError):
    """A model request that failed for infrastructure reasons (timeout, refused or dropped connection, HTTP 5xx).
    The episode ends without an outcome and evaluations rerun it; ``infra_error`` is kept in its summary."""

    def __init__(self, infra_error):
        super().__init__(f"model request failed ({infra_error['kind']}): {infra_error['error']}")
        self.infra_error = infra_error


def infra_failure(error):
    """"timeout", "connection" or "http_<5xx>" for an infrastructure failure of a model request; None for anything
    else (a 4xx such as a prompt over the context length, a malformed reply, a bug)."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, ModelHTTPError):
            return f"http_{error.status}" if error.status >= 500 else None
        if isinstance(error, TimeoutError):
            return "timeout"
        if isinstance(error, urllib.error.URLError):
            reason = error.reason
            if isinstance(reason, TimeoutError):
                return "timeout"
            return "connection" if isinstance(reason, OSError) else None
        if isinstance(error, (ConnectionError, http.client.HTTPException)):
            return "connection"
        error = error.__cause__
    return None


class ChatModel:
    def __init__(self, config):
        self.config = config

    def _post(self, url, payload, timeout_seconds, what):
        request = urllib.request.Request(url, data=dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=min(timeout_seconds, self.config.timeout_seconds)) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            raise ModelHTTPError(f"{what} returned HTTP {error.code}: {detail}", error.code) from None

    def generate(self, messages, tools, *, timeout_seconds):
        payload = {
            "model": self.config.name,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "stream": False,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            **self.config.extra_body,
        }
        if self.config.thinking_token_budget is not None:
            payload["thinking_token_budget"] = self.config.thinking_token_budget
        raw = self._post(self.config.base_url.rstrip("/") + "/chat/completions", payload, timeout_seconds,
                         "Model API")
        choice = raw["choices"][0]
        message = dict(choice["message"])
        if message.get("role") != "assistant":
            raise ValueError("Model returned a non-assistant message")
        # vLLM versions name the reasoning field differently; keep one name in the history.
        if message.get("reasoning_content") is None and message.get("reasoning") is not None:
            message["reasoning_content"] = message["reasoning"]
        return ModelReply(message, raw.get("usage") or {}, choice.get("finish_reason"))

    def count_tokens(self, messages, tools, *, timeout_seconds):
        payload = {"model": self.config.name, "messages": messages, "tools": tools, "add_generation_prompt": True}
        if "chat_template_kwargs" in self.config.extra_body:
            payload["chat_template_kwargs"] = self.config.extra_body["chat_template_kwargs"]
        base = self.config.base_url.rstrip("/")
        if base.endswith("/v1"):  # /tokenize sits beside /v1, not below it
            base = base[:-3]
        raw = self._post(base.rstrip("/") + "/tokenize", payload, timeout_seconds, "Tokenize API")
        count = raw.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Tokenize API returned an invalid count")
        return count


def _token_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def summarize_usage(usages, *, expected_calls=0):
    usages = list(usages)
    keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    totals = {key: sum(u[key] for u in usages if _token_count(u.get(key))) for key in keys}
    totals['model_calls'] = max(expected_calls, len(usages))
    totals['token_usage_complete'] = bool(usages) and len(usages) == totals['model_calls'] and all(
        all(_token_count(u.get(k)) for k in keys) for u in usages)
    return totals
