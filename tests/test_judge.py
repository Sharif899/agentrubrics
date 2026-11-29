"""LLM-as-judge grading against the stub server."""

import json

import pytest

from agentrubrics.datasets import EvalTask
from agentrubrics.errors import ProviderError
from agentrubrics.judge import LLMJudge
from agentrubrics.rubrics import Criterion

from .conftest import make_client


def _judge(stub_server, **overrides):
    base_url, state = stub_server
    client = make_client(base_url)
    return LLMJudge(client, **overrides), state


def _criterion() -> Criterion:
    return Criterion(
        id="correctness",
        name="Correctness",
        description="The answer is right.",
        scale_max=4,
    )


def _task() -> EvalTask:
    return EvalTask(id="t1", prompt="What is 2 + 2?", reference="4")


def test_grade_parses_score_and_rationale(stub_server):
    judge, state = _judge(stub_server)
    state.queue_text(json.dumps({"score": 4, "rationale": "Exactly right."}))
    result = judge.grade(_task(), "4", _criterion())
    assert result.score == 4
    assert result.rationale == "Exactly right."
    assert result.criterion_id == "correctness"
    sent = state.requests[0]["messages"]
    assert any("Correctness" in m["content"] for m in sent)
    assert any("What is 2 + 2?" in m["content"] for m in sent)
    assert any("4" in m["content"] for m in sent)


def test_grade_accepts_json_with_surrounding_text(stub_server):
    judge, state = _judge(stub_server)
    state.queue_text('Here is my verdict: {"score": 2, "rationale": "Half right."}')
    assert judge.grade(_task(), "5", _criterion()).score == 2


def test_grade_retries_unparseable_reply_then_succeeds(stub_server):
    judge, state = _judge(stub_server, max_retries=2)
    state.queue_text("I refuse to answer in JSON.")
    state.queue_text(json.dumps({"score": 3, "rationale": "Mostly right."}))
    assert judge.grade(_task(), "4", _criterion()).score == 3
    assert len(state.requests) == 2


def test_grade_rejects_out_of_range_score(stub_server):
    judge, state = _judge(stub_server, max_retries=1)
    state.queue_text(json.dumps({"score": 9, "rationale": "Too generous."}))
    state.queue_text(json.dumps({"score": 9, "rationale": "Too generous."}))
    with pytest.raises(ProviderError, match="outside the 0 to 4 scale"):
        judge.grade(_task(), "4", _criterion())


def test_grade_gives_up_after_retries(stub_server):
    judge, state = _judge(stub_server, max_retries=1)
    state.queue_text("not json")
    state.queue_text("still not json")
    with pytest.raises(ProviderError, match="no JSON object"):
        judge.grade(_task(), "4", _criterion())
    assert len(state.requests) == 2


def test_grade_rejects_non_integer_score(stub_server):
    judge, state = _judge(stub_server, max_retries=0)
    state.queue_text(json.dumps({"score": "four", "rationale": "Words."}))
    with pytest.raises(ProviderError, match="must be an integer"):
        judge.grade(_task(), "4", _criterion())
