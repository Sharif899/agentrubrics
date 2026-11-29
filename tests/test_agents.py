"""Agents: the deterministic math agent and the chat model agent."""

from agentrubrics.agents import LocalMathAgent, OpenAICompatibleAgent
from agentrubrics.datasets import EvalTask

from .conftest import make_client


def test_local_math_agent_computes_each_operator():
    agent = LocalMathAgent()
    cases = [
        ("What is 17 + 25?", "42"),
        ("Compute 8 * 6.", "48"),
        ("What is 100 - 37?", "63"),
        ("What is 10 / 4?", "2.5"),
        ("What is 144 / 12?", "12"),
    ]
    for prompt, expected in cases:
        result = agent(EvalTask(id="t", prompt=prompt))
        assert result.answer == expected, prompt
        assert result.trace[0].startswith("Extracted expression:")
        assert result.trace[1] == f"Computed result: {expected}"


def test_local_math_agent_handles_chained_operations():
    agent = LocalMathAgent()
    result = agent(EvalTask(id="t", prompt="What is 7 * 9 + 3?"))
    assert result.answer == "66"


def test_local_math_agent_is_honest_when_it_cannot_solve():
    agent = LocalMathAgent()
    result = agent(EvalTask(id="t", prompt="What is the capital of France?"))
    assert result.answer == "I cannot solve this."
    assert "No arithmetic expression" in result.trace[0]


def test_local_math_agent_handles_division_by_zero():
    agent = LocalMathAgent()
    result = agent(EvalTask(id="t", prompt="What is 5 / 0?"))
    assert result.answer == "I cannot solve this."
    assert "Evaluation failed" in result.trace[1]


def test_chat_agent_sends_task_and_records_trace(stub_server):
    base_url, state = stub_server
    state.queue_text("42")
    agent = OpenAICompatibleAgent(
        make_client(base_url), system_prompt="Answer briefly."
    )
    result = agent(EvalTask(id="t", prompt="What is 6 * 7?"))
    assert result.answer == "42"
    assert result.model == "stub-model"
    sent = state.requests[0]["messages"]
    assert sent[0] == {"role": "system", "content": "Answer briefly."}
    assert sent[1] == {"role": "user", "content": "What is 6 * 7?"}
    assert result.trace[0] == "system: Answer briefly."
    assert result.trace[-1] == "assistant: 42"
    assert result.metadata["usage"]["total_tokens"] == 15


def test_chat_agent_uses_config_model_when_none_given(stub_server):
    base_url, state = stub_server
    state.queue_text("done")
    agent = OpenAICompatibleAgent(make_client(base_url))
    assert agent.model == "stub-model"
    agent(EvalTask(id="t", prompt="hi"))
    assert state.requests[0]["model"] == "stub-model"


def test_chat_agent_respects_explicit_model(stub_server):
    base_url, state = stub_server
    state.queue_text("done")
    agent = OpenAICompatibleAgent(make_client(base_url), model="other-model")
    assert agent.model == "other-model"
    assert agent.model_id == "other-model"
