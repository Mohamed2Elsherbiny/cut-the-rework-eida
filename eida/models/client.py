"""Minimal OpenAI-compatible chat client using only the standard library.

The base URL/model wiring stays exactly on ``CTR_BASE_URL`` / ``CTR_MODEL`` /
``CTR_API_KEY`` so the challenge organiser can point EIDA at the fixed open
model server and count tokens.
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from eida.core.configuration import EIDAConfig


class ModelClientError(RuntimeError):
    """Raised when a model server call fails."""


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    usage_reported: bool
    raw_response: dict[str, Any] | None = None


def estimate_tokens(text: str) -> int:
    """Conservative local token estimate used only when the server omits usage."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


class OpenAIChatClient:
    """POST {base_url}/chat/completions with deterministic sampling defaults."""

    def __init__(self, config: EIDAConfig):
        self.config = config

    def chat(
        self,
        system: str,
        prompt: str,
        purpose: str = "inference",
        max_tokens: int | None = None,
    ) -> ChatResult:
        cfg = self.config
        body = json.dumps({
            "model": cfg.model,
            "temperature": cfg.temperature,
            "max_tokens": max_tokens if max_tokens is not None else cfg.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        })
        request = urllib.request.Request(
            f"{cfg.base_url}/chat/completions",
            data=body.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg.api_key}",
            },
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=cfg.request_timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300] if hasattr(exc, "read") else b""
            raise ModelClientError(
                f"The model server at {cfg.base_url} answered {exc.code}: {detail!r}. "
                f"Check CTR_MODEL ({cfg.model!r}) matches a served model."
            ) from exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            raise ModelClientError(
                f"Could not reach a model server at {cfg.base_url} ({exc})."
            ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise ModelClientError(
                f"Model server returned an unexpected chat response: {raw[:300]!r}"
            ) from exc
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = json.dumps(content)
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict) and "prompt_tokens" in usage and "completion_tokens" in usage:
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
            usage_reported = True
        else:
            prompt_tokens = estimate_tokens(system + "\n" + prompt)
            completion_tokens = estimate_tokens(content)
            total_tokens = prompt_tokens + completion_tokens
            usage_reported = False
        return ChatResult(
            text=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=elapsed_ms,
            usage_reported=usage_reported,
            raw_response=data if isinstance(data, dict) else None,
        )
