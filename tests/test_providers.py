"""ChatClient against the local stub server."""

import pytest

from agentrubrics.errors import ConfigurationError, ProviderError, RateLimitError
from agentrubrics.providers import config_from_env

from .conftest import make_client


def test_success_parses_text_usage_and_model(stub_server):
    base_url, state = stub_server
    state.queue_text("Hello back.", model="stub-model")
    with make_client(base_url) as client:
        reply = client.complete([{"role": "user", "content": "Hello"}])
    assert reply.text == "Hello back."
    assert reply.model == "stub-model"
    assert reply.usage["total_tokens"] == 15
    assert reply.latency_ms >= 0
    assert len(state.requests) == 1
    assert state.requests[0]["model"] == "stub-model"
    assert state.requests[0]["messages"][0]["content"] == "Hello"
    assert state.requests[0]["temperature"] == 0.0


def test_429_then_success_retries_once(stub_server):
    base_url, state = stub_server
    state.queue(429, {"error": {"message": "slow down"}})
    state.queue_text("After the limit.")
    with make_client(base_url) as client:
        reply = client.complete([{"role": "user", "content": "Hi"}])
    assert reply.text == "After the limit."
    assert len(state.requests) == 2


def test_429_every_time_raises_rate_limit(stub_server):
    base_url, state = stub_server
    for _ in range(4):
        state.queue(429, {"error": {"message": "slow down"}})
    with make_client(base_url, max_retries=3) as client, pytest.raises(RateLimitError):
        client.complete([{"role": "user", "content": "Hi"}])
    assert len(state.requests) == 4


def test_500_then_success_retries(stub_server):
    base_url, state = stub_server
    state.queue(500, {"error": {"message": "broke"}})
    state.queue(500, {"error": {"message": "broke again"}})
    state.queue_text("Third try worked.")
    with make_client(base_url, max_retries=3) as client:
        reply = client.complete([{"role": "user", "content": "Hi"}])
    assert reply.text == "Third try worked."
    assert len(state.requests) == 3


def test_400_is_not_retried(stub_server):
    base_url, state = stub_server
    state.queue(400, {"error": {"message": "bad request"}})
    with make_client(base_url) as client, pytest.raises(ProviderError, match="HTTP 400"):
        client.complete([{"role": "user", "content": "Hi"}])
    assert len(state.requests) == 1


def test_response_without_choices_is_an_error(stub_server):
    base_url, state = stub_server
    state.queue(200, {"model": "stub-model"})
    with make_client(base_url) as client, pytest.raises(ProviderError, match="not OpenAI shaped"):
        client.complete([{"role": "user", "content": "Hi"}])


def test_config_from_env_needs_api_key(monkeypatch):
    monkeypatch.delenv("AGENTRUBRICS_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="AGENTRUBRICS_API_KEY"):
        config_from_env()


def test_config_from_env_reads_overrides(monkeypatch):
    monkeypatch.setenv("AGENTRUBRICS_API_KEY", "hf-test-token")
    monkeypatch.setenv("AGENTRUBRICS_BASE_URL", "https://router.huggingface.co/v1")
    monkeypatch.setenv("AGENTRUBRICS_MODEL", "some/model")
    config = config_from_env()
    assert config.api_key == "hf-test-token"
    assert config.base_url == "https://router.huggingface.co/v1"
    assert config.model == "some/model"


def test_config_from_env_defaults(monkeypatch):
    monkeypatch.setenv("AGENTRUBRICS_API_KEY", "k")
    monkeypatch.delenv("AGENTRUBRICS_BASE_URL", raising=False)
    monkeypatch.delenv("AGENTRUBRICS_MODEL", raising=False)
    config = config_from_env()
    assert config.base_url == "https://router.huggingface.co/v1"
    assert config.model == "meta-llama/Llama-3.1-8B-Instruct"
