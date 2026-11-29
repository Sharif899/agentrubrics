"""Comparing runs and exporting leaderboards."""

import json

import pytest

from agentrubrics.agents import LocalMathAgent
from agentrubrics.compare import compare_runs
from agentrubrics.datasets import EvalDataset, EvalTask, load_dataset
from agentrubrics.errors import ValidationError
from agentrubrics.rubrics import load_rubric
from agentrubrics.runner import run_eval


def _runs(examples_dir):
    dataset = load_dataset(str(examples_dir / "quickstart_dataset.jsonl"))
    rubric = load_rubric(str(examples_dir / "quickstart_rubric.yaml"))
    good = run_eval(dataset, rubric, LocalMathAgent())
    wrong = EvalDataset(
        name=dataset.name,
        version=dataset.version,
        tasks=[
            EvalTask(id="w1", prompt="What is 1 + 1?", reference="3"),
            EvalTask(id="w2", prompt="What is 2 + 2?", reference="4"),
        ],
    )
    bad = run_eval(wrong, rubric, LocalMathAgent())
    return good, bad


def test_leaderboard_ranks_best_first(examples_dir):
    good, bad = _runs(examples_dir)
    board = compare_runs([bad, good])
    assert [row.agent for row in board.rows] == ["local-math", "local-math"]
    assert board.rows[0].overall == pytest.approx(1.0)
    assert board.rows[1].overall == pytest.approx(2 / 3)
    assert board.rows[0].pass_rate == 1.0
    assert board.rows[1].pass_rate == 0.5
    assert board.rows[0].n == 6
    assert board.rows[1].n == 2


def test_markdown_contains_a_table_with_scores(examples_dir):
    good, bad = _runs(examples_dir)
    text = compare_runs([good, bad]).to_markdown()
    assert text.startswith("# Leaderboard: quickstart_dataset / quickstart-math")
    assert "| Agent | Model | Overall | Pass rate | n | correctness | format |" in text
    assert "| local-math | local-math | 1.000 | 100.0% | 6 | 4.00 | 4.00 |" in text


def test_json_export_roundtrips(examples_dir):
    good, bad = _runs(examples_dir)
    data = json.loads(compare_runs([good, bad]).to_json())
    assert data["dataset_name"] == "quickstart_dataset"
    assert data["rubric_name"] == "quickstart-math"
    assert len(data["rows"]) == 2
    assert data["rows"][0]["overall"] == pytest.approx(1.0)
    assert data["rows"][0]["per_criterion"]["correctness"] == 4.0


def test_comparing_runs_from_different_datasets_is_an_error(examples_dir):
    good, _ = _runs(examples_dir)
    other = EvalDataset(
        name="other",
        version="1",
        tasks=[EvalTask(id="x", prompt="What is 1 + 1?", reference="2")],
    )
    rubric = load_rubric(str(examples_dir / "quickstart_rubric.yaml"))
    other_run = run_eval(other, rubric, LocalMathAgent())
    with pytest.raises(ValidationError, match="share one dataset"):
        compare_runs([good, other_run])


def test_comparing_a_single_run_is_an_error(examples_dir):
    good, _ = _runs(examples_dir)
    with pytest.raises(ValidationError, match="at least two runs"):
        compare_runs([good])
