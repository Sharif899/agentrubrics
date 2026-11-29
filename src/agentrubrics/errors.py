"""Typed errors for agentrubrics.

The library raises these; it never prints tracebacks to the user and never
returns HTTP responses. Callers catch AgentRubricsError for any library
failure.
"""

from __future__ import annotations


class AgentRubricsError(Exception):
    """Base error for the library."""


class ValidationError(AgentRubricsError):
    """Input failed validation (bad rubric, dataset, score, or argument)."""


class ConfigurationError(AgentRubricsError):
    """Required configuration (for example, provider credentials) is missing."""


class NotFoundError(AgentRubricsError):
    """A requested record (dataset task, review item, run) does not exist."""


class ProviderError(AgentRubricsError):
    """The model provider call failed."""

    def __init__(
        self,
        message: str,
        kind: str = "server",
        detail: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind
        self.detail = detail or {}


class RateLimitError(ProviderError):
    """The provider refused the call because of rate limiting."""

    def __init__(self, message: str, detail: dict | None = None) -> None:
        super().__init__(message, kind="rate_limit", detail=detail)
