"""OpenAI compatible chat completions client.

This module contains ONLY a real HTTP client for an OpenAI compatible chat
completions endpoint. There are no mock providers, no scripted responses,
and no fake models anywhere in the library. A live run needs a real API
key and base URL, supplied through environment variables.

The default base URL is the Hugging Face Inference Providers router, so
the library works with any model served there when a Hugging Face token
is supplied as the API key. Any other OpenAI compatible endpoint works
by setting AGENTRUBRICS_BASE_URL.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Self

import httpx

from .errors import ConfigurationError, ProviderError, RateLimitError

DEFAULT_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_S = 1.0


@dataclass
class ProviderConfig:
    """Configuration for one OpenAI compatible endpoint."""

    base_url: str
    api_key: str
    model: str
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_base_s: float = DEFAULT_RETRY_BASE_S
    proxy: str | None = None


@dataclass
class ChatResponse:
    """A completed chat completion call."""

    text: str
    model: str
    usage: dict
    latency_ms: int
    raw: dict = field(default_factory=dict)


def config_from_env() -> ProviderConfig:
    """Build a provider config from environment variables only.

    Required: AGENTRUBRICS_API_KEY. Optional: AGENTRUBRICS_BASE_URL,
    AGENTRUBRICS_MODEL, AGENTRUBRICS_TIMEOUT, AGENTRUBRICS_MAX_RETRIES,
    AGENTRUBRICS_PROXY.
    """
    api_key = os.environ.get("AGENTRUBRICS_API_KEY", "")
    if not api_key:
        raise ConfigurationError(
            "AGENTRUBRICS_API_KEY is not set. Live runs need a real API "
            "key; for Hugging Face Inference Providers use a Hugging Face "
            "token. See .env.example for the full list of variables."
        )
    return ProviderConfig(
        base_url=os.environ.get("AGENTRUBRICS_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
        api_key=api_key,
        model=os.environ.get("AGENTRUBRICS_MODEL", DEFAULT_MODEL),
        timeout_s=float(os.environ.get("AGENTRUBRICS_TIMEOUT", DEFAULT_TIMEOUT_S)),
        max_retries=int(os.environ.get("AGENTRUBRICS_MAX_RETRIES", DEFAULT_MAX_RETRIES)),
        proxy=os.environ.get("AGENTRUBRICS_PROXY"),
    )


class ChatClient:
    """Synchronous client for an OpenAI compatible chat endpoint."""

    def __init__(self, config: ProviderConfig, transport: httpx.BaseTransport | None = None) -> None:
        self.config = config
        # trust_env=False: the client connects directly to the configured
        # endpoint. Ambient proxy variables must not silently redirect
        # provider calls, and a malformed NO_PROXY entry breaks httpx
        # before a single request is made. A proxy is only used when one
        # is configured explicitly.
        self._client = httpx.Client(
            base_url=config.base_url,
            timeout=config.timeout_s,
            transport=transport,
            trust_env=False,
            proxy=config.proxy,
            headers={"Authorization": f"Bearer {config.api_key}"},
        )

    def complete(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        """Send one chat completion request, retrying 429 and 5xx."""
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        started = time.monotonic()
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = self._client.post("/chat/completions", json=payload)
            except httpx.RequestError as exc:
                last_error = ProviderError(f"Provider request failed: {exc}")
                if attempt == self.config.max_retries:
                    raise last_error from exc
                self._sleep(attempt, None)
                continue
            if response.status_code == 429:
                if attempt == self.config.max_retries:
                    raise RateLimitError(
                        "Provider rate limit (HTTP 429) after retries.",
                        detail={"status": 429},
                    )
                self._sleep(attempt, response.headers.get("retry-after"))
                continue
            if response.status_code >= 500:
                last_error = ProviderError(
                    f"Provider server error (HTTP {response.status_code}).",
                    detail={"status": response.status_code},
                )
                if attempt == self.config.max_retries:
                    raise last_error
                self._sleep(attempt, response.headers.get("retry-after"))
                continue
            if response.status_code >= 400:
                raise ProviderError(
                    f"Provider request rejected (HTTP {response.status_code}): "
                    f"{response.text[:500]}",
                    kind="client",
                    detail={"status": response.status_code},
                )
            try:
                data = response.json()
                text = data["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ProviderError(
                    f"Provider returned a response that is not OpenAI shaped: {exc}"
                ) from exc
            latency_ms = int((time.monotonic() - started) * 1000)
            return ChatResponse(
                text=text if text is not None else "",
                model=str(data.get("model", self.config.model)),
                usage=dict(data.get("usage", {})),
                latency_ms=latency_ms,
                raw=data,
            )
        raise last_error or ProviderError("Provider call failed.")

    def _sleep(self, attempt: int, retry_after: str | None) -> None:
        if retry_after is not None:
            try:
                time.sleep(float(retry_after))
                return
            except ValueError:
                pass
        time.sleep(self.config.retry_base_s * (2**attempt))

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
