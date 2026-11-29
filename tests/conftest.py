"""Shared fixtures: a local stub OpenAI server and sample assets.

The stub server records OpenAI-shaped responses in a queue and serves
them to the real ChatClient over real HTTP, so provider and judge tests
run fully offline without any fake model in the library.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


class StubState:
    """Queued responses and recorded requests for one stub server."""

    def __init__(self) -> None:
        self.queued: list[tuple[int, dict]] = []
        self.requests: list[dict] = []

    def queue(self, status: int, payload: dict) -> None:
        self.queued.append((status, payload))

    def queue_text(self, text: str, model: str = "stub-model") -> None:
        self.queue(
            200,
            {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )


def _make_handler(state: StubState):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                payload = json.loads(body)
            except ValueError:
                payload = {}
            state.requests.append(payload)
            if state.queued:
                status, data = state.queued.pop(0)
            else:
                status, data = 200, {"choices": []}
            raw = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args: object) -> None:
            pass

    return Handler


@pytest.fixture
def stub_server():
    """A local OpenAI-shaped server. Yields (base_url, state)."""
    state = StubState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", state
    finally:
        server.shutdown()
        server.server_close()


def make_client(base_url: str, **overrides):
    """A ChatClient pointed at the stub server with fast retries."""
    from agentrubrics.providers import ChatClient, ProviderConfig

    config = ProviderConfig(
        base_url=base_url,
        api_key="test-key",
        model="stub-model",
        retry_base_s=0.01,
        **overrides,
    )
    return ChatClient(config)


@pytest.fixture
def examples_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def sample_rubric_dict() -> dict:
    return {
        "name": "sample",
        "version": "1.0",
        "description": "Two criteria, one weighted double.",
        "pass_threshold": 0.6,
        "criteria": [
            {
                "id": "correctness",
                "name": "Correctness",
                "description": "The answer is right.",
                "weight": 2.0,
                "scale_max": 4,
                "scorer": "exact",
            },
            {
                "id": "format",
                "name": "Format",
                "description": "The answer is a single number.",
                "weight": 1.0,
                "scale_max": 4,
                "scorer": "regex",
                "scorer_options": {"pattern": r"^-?\d+(\.\d+)?$"},
            },
        ],
    }


@pytest.fixture
def sample_tasks() -> list[dict]:
    return [
        {"id": "t1", "prompt": "What is 2 + 2?", "reference": "4"},
        {"id": "t2", "prompt": "What is 3 * 3?", "reference": "9", "category": "math"},
        {"id": "t3", "prompt": "What is 10 / 4?", "reference": "2.5"},
    ]
