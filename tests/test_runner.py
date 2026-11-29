"""End-to-end runs: scoring, aggregation, failure recording, persistence."""

import json

import pytest

from agentrubrics.agents import LocalMathAgent
from agentrubrics.datasets import EvalDataset, EvalTask, load_dataset
from agentrubrics.errors import ValidationError
from agentrubrics.judge import LLMJudge
from agentrubrics.rubrics import load_rubric
from agentrubrics.runner import RunResult, run_eval

from .conftest import make_client


def _quickstart(examples_dir):
    dataset = load_dataset(str(examples_dir / "quickstart_dataset.jsonl"))
    rubric = load_rubric(str(examples_dir / "quickstart_rubric.yaml"))
    return dataset, rubric


def test_quickstart_run_scores_everything(examples_dir):
    dataset, rubric = _quickstart(examples_dir)
    result = run_eval(dataset, rubric, LocalMathAgent())
    assert result.n == 6
    assert result.overall_mean == pytest.approx(1.0)
    assert result.pass_rate == 1.0
    assert result.per_criterion_mean() == {"correctness": 4.0, "format": 4.0}
    assert result.per_category_mean() == {"uncategorised": 1.0}
    assert result.dataset_hash == dataset.content_hash
    assert result.rubric_hash == rubric.content_hash
    assert result.agent_name == "local-math"
    assert all(r.error is None for r in result.results)


def test_wrong_answers_lower_the_score(examples_dir):
    dataset, rubric = _quickstart(examples_dir)
    wrong = EvalDataset(
        name=dataset.name,
        version=dataset.version,
        tasks=[
            EvalTask(id="w1", prompt="What is 1 + 1?", reference="3"),
            EvalTask(id="w2", prompt="What is 2 + 2?", reference="4"),
        ],
    )
    result = run_eval(wrong, rubric, LocalMathAgent())
    # w1: correctness 0/4, format 4/4 -> overall (0 + 0.5) / 1.5 = 1/3.
    # w2: both criteria full -> overall 1. Mean of the two is 2/3.
    assert result.results[0].overall == pytest.approx(1 / 3)
    assert result.results[0].passed is False
    assert result.results[1].overall == pytest.approx(1.0)
    assert result.overall_mean == pytest.approx(2 / 3)
    assert result.pass_rate == 0.5


def test_judge_criterion_uses_the_judge(stub_server, examples_dir):
    dataset, rubric = _quickstart(examples_dir)
    base_url, state = stub_server
    state.queue_text(json.dumps({"score": 4, "rationale": "Right."}))
    state.queue_text(json.dumps({"score": 2, "rationale": "Half right."}))
    judge = LLMJudge(make_client(base_url))
    one = EvalDataset(
        name=dataset.name,
        version=dataset.version,
        tasks=dataset.tasks[:2],
    )
    result = run_eval(
        one, rubric, LocalMathAgent(), scorer_map={"correctness": "judge"}, judge=judge
    )
    assert result.results[0].criterion_scores["correctness"] == 4.0
    assert result.results[1].criterion_scores["correctness"] == 2.0
    assert len(state.requests) == 2


def test_judge_criterion_without_judge_is_an_error(examples_dir):
    dataset, rubric = _quickstart(examples_dir)
    with pytest.raises(ValidationError, match="no LLMJudge"):
        run_eval(dataset, rubric, LocalMathAgent(), scorer_map={"correctness": "judge"})


def test_unknown_scorer_in_map_is_an_error(examples_dir):
    dataset, rubric = _quickstart(examples_dir)
    with pytest.raises(ValidationError, match="Unknown scorer"):
        run_eval(dataset, rubric, LocalMathAgent(), scorer_map={"correctness": "magic"})


def test_unknown_criterion_in_map_is_an_error(examples_dir):
    dataset, rubric = _quickstart(examples_dir)
    with pytest.raises(ValidationError, match="no criterion"):
        run_eval(dataset, rubric, LocalMathAgent(), scorer_map={"nope": "exact"})


def test_agent_failure_is_recorded_not_hidden(examples_dir):
    dataset, rubric = _quickstart(examples_dir)

    def broken_agent(task):
        raise RuntimeError("boom")

    broken_agent.name = "broken"
    broken_agent.model_id = "broken"
    result = run_eval(dataset, rubric, broken_agent, max_tasks=1)
    assert result.results[0].error == "RuntimeError: boom"
    assert result.results[0].overall == 0.0
    assert result.results[0].passed is False
    assert result.results[0].answer == ""


def test_max_tasks_limits_the_run(examples_dir):
    dataset, rubric = _quickstart(examples_dir)
    result = run_eval(dataset, rubric, LocalMathAgent(), max_tasks=2)
    assert result.n == 2


def test_run_save_and_load_roundtrip(examples_dir, tmp_path):
    dataset, rubric = _quickstart(examples_dir)
    result = run_eval(dataset, rubric, LocalMathAgent())
    path = tmp_path / "run.json"
    result.save(str(path))
    loaded = RunResult.load(str(path))
    assert loaded.to_dict() == result.to_dict()
    assert loaded.overall_mean == pytest.approx(1.0)
