"""Thin OpenRouter client (OpenAI-compatible API) shared by all benchmarks.

Features:
- retries with exponential backoff + jitter on 429 / 5xx / connection errors / empty responses
- graceful degradation of request parameters per model: if a provider rejects
  `response_format` (JSON schema) or `temperature`, the request is retried without
  it and the working configuration is remembered for subsequent calls
- captures usage, OpenRouter-reported cost, latency
"""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
)

BASE_URL = "https://openrouter.ai/api/v1"


class EmptyResponseError(RuntimeError):
    """Provider returned no choices / no content (treated as retryable)."""


class TruncatedResponseError(RuntimeError):
    """No content because the output limit was hit (finish_reason="length"), typically
    spent on reasoning. Not retried: the same request at the same max_tokens mostly fails again.
    Carries the usage (incl. cost) of the truncated call, which is still billed."""

    def __init__(self, msg: str, usage: dict[str, Any] | None = None):
        super().__init__(msg)
        self.usage = usage or {}


@dataclass
class ChatResult:
    text: str
    response_model: str | None
    finish_reason: str | None
    usage: dict[str, Any]
    cost: float | None
    latency_s: float
    used_response_format: bool
    temperature_used: float | None
    provider: str | None = None
    attempts: int = 1
    degraded_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, EmptyResponseError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


class OpenRouterClient:
    def __init__(
        self,
        api_key: str | None = None,
        max_retries: int = 6,
        timeout: float = 300.0,
        app_title: str = "vlm-vision-benchmark",
    ):
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.client = OpenAI(
            base_url=BASE_URL,
            api_key=key,
            max_retries=0,  # we handle retries ourselves
            timeout=timeout,
            default_headers={"X-Title": app_title},
        )
        self.max_retries = max_retries
        # model -> (use_response_format, use_temperature) that last worked
        self._param_memo: dict[str, tuple[bool, bool]] = {}
        self._lock = threading.Lock()

    def _configs(self, model: str, want_rf: bool, want_temp: bool) -> list[tuple[bool, bool]]:
        with self._lock:
            memo = self._param_memo.get(model)
        candidates = [(want_rf, want_temp), (False, want_temp), (False, False)]
        if memo is not None:
            candidates = [memo] + candidates
        seen, out = set(), []
        for c in candidates:
            c = (c[0] and want_rf, c[1] and want_temp)
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = 0.0,
        max_tokens: int = 4096,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResult:
        configs = self._configs(model, response_format is not None, temperature is not None)
        degraded: list[str] = []
        last_exc: Exception | None = None
        for use_rf, use_temp in configs:
            try:
                res = self._chat_with_retries(
                    model,
                    messages,
                    temperature=temperature if use_temp else None,
                    max_tokens=max_tokens,
                    response_format=response_format if use_rf else None,
                    extra_body=extra_body,
                )
            except BadRequestError as exc:  # parameter not supported -> degrade
                last_exc = exc
                degraded.append(f"rf={use_rf},temp={use_temp}: {str(exc)[:300]}")
                continue
            with self._lock:
                self._param_memo[model] = (use_rf, use_temp)
            res.degraded_reasons = degraded
            return res
        assert last_exc is not None
        raise last_exc

    def _chat_with_retries(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None,
        max_tokens: int,
        response_format: dict[str, Any] | None,
        extra_body: dict[str, Any] | None,
    ) -> ChatResult:
        kwargs: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if response_format is not None:
            kwargs["response_format"] = response_format
        body = {"usage": {"include": True}}
        if extra_body:
            body.update(extra_body)
        kwargs["extra_body"] = body

        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                latency = time.perf_counter() - t0
                if not resp.choices:
                    err = getattr(resp, "error", None) or (resp.model_extra or {}).get("error")
                    raise EmptyResponseError(f"no choices returned: {err}")
                choice = resp.choices[0]
                text = choice.message.content or ""
                if not text.strip():
                    if choice.finish_reason == "length":
                        u = resp.usage.model_dump() if resp.usage else {}
                        raise TruncatedResponseError(
                            f"output limit hit with no content (max_tokens={max_tokens}, "
                            f"completion_tokens={u.get('completion_tokens')}); raise vlm.max_tokens",
                            usage=u,
                        )
                    raise EmptyResponseError(f"empty content (finish_reason={choice.finish_reason})")
                usage = resp.usage.model_dump() if resp.usage else {}
                cost = usage.get("cost")
                return ChatResult(
                    text=text,
                    response_model=resp.model,
                    finish_reason=choice.finish_reason,
                    usage=usage,
                    cost=float(cost) if cost is not None else None,
                    latency_s=latency,
                    used_response_format=response_format is not None,
                    temperature_used=temperature,
                    provider=(resp.model_extra or {}).get("provider"),
                    attempts=attempt,
                )
            except Exception as exc:  # noqa: BLE001
                if not _is_retryable(exc) or attempt == self.max_retries:
                    raise
                sleep = min(60.0, 2.0 ** attempt) * (0.5 + random.random())
                time.sleep(sleep)
        raise RuntimeError("unreachable")
