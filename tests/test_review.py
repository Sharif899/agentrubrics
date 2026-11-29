"""Blind review: hidden identity, agreement, adjudication, persistence."""

import pytest

from agentrubrics.agents import LocalMathAgent
from agentrubrics.datasets import load_dataset
from agentrubrics.errors import NotFoundError, ValidationError
from agentrubrics.review import BlindReviewQueue
from agentrubrics.rubrics import load_rubric
from agentrubrics.runner import run_eval


@pytest.fixture
def queue_with_run(examples_dir):
    dataset = load_dataset(str(examples_dir / "quickstart_dataset.jsonl"))
    rubric = load_rubric(str(examples_dir / "quickstart_rubric.yaml"))
    run = run_eval(dataset, rubric, LocalMathAgent())
    queue = BlindReviewQueue()
    ids = queue.add_run(run)
    return queue, ids


def test_blind_items_hide_agent_and_model(queue_with_run):
    queue, ids = queue_with_run
    items = queue.open_items()
    assert [item.item_id for item in items] == ids
    for item in items:
        assert not hasattr(item, "agent_name")
        assert not hasattr(item, "model")
        assert "local-math" not in repr(item)
    assert items[0].task_id == "math-1"
    assert items[0].scales == {"correctness": 4, "format": 4}


def test_two_agreeing_reviews_settle_with_the_median(queue_with_run):
    queue, ids = queue_with_run
    assert queue.submit(ids[0], "ada", {"correctness": 4, "format": 4}) == "open"
    assert queue.final_scores(ids[0]) is None
    # A one-point gap is a normal difference of opinion, not a dispute.
    assert (
        queue.submit(ids[0], "grace", {"correctness": 3, "format": 4}) == "reviewed"
    )
    assert queue.final_scores(ids[0]) == {"correctness": 3.5, "format": 4.0}


def test_disagreement_needs_adjudication_then_settles(queue_with_run):
    queue, ids = queue_with_run
    queue.submit(ids[0], "ada", {"correctness": 4, "format": 4})
    status = queue.submit(ids[0], "grace", {"correctness": 1, "format": 4})
    assert status == "needs_adjudication"
    assert queue.final_scores(ids[0]) is None
    assert (
        queue.adjudicate(ids[0], "linus", {"correctness": 3, "format": 4})
        == "adjudicated"
    )
    assert queue.final_scores(ids[0]) == {"correctness": 3.0, "format": 4.0}


def test_third_review_can_trigger_adjudication(queue_with_run):
    queue, ids = queue_with_run
    queue.submit(ids[0], "ada", {"correctness": 4, "format": 4})
    queue.submit(ids[0], "grace", {"correctness": 3, "format": 4})
    assert queue.open_items()[0].status == "reviewed"
    status = queue.submit(ids[0], "linus", {"correctness": 0, "format": 4})
    assert status == "needs_adjudication"


def test_small_differences_do_not_trigger_adjudication(queue_with_run):
    queue, ids = queue_with_run
    queue.submit(ids[0], "ada", {"correctness": 4, "format": 4})
    status = queue.submit(ids[0], "grace", {"correctness": 3, "format": 4})
    assert status == "reviewed"


def test_scores_validated_against_each_criterion_scale(queue_with_run):
    queue, ids = queue_with_run
    with pytest.raises(ValidationError, match="between 0 and 4"):
        queue.submit(ids[0], "ada", {"correctness": 5, "format": 4})


def test_non_default_scale_is_respected(examples_dir):
    dataset = load_dataset(str(examples_dir / "quickstart_dataset.jsonl"))
    rubric = load_rubric(str(examples_dir / "quickstart_rubric.yaml"))
    run = run_eval(dataset, rubric, LocalMathAgent())
    queue = BlindReviewQueue()
    ids = queue.add_run(run, scales={"correctness": 5, "format": 4})
    assert queue.open_items()[0].scales == {"correctness": 5, "format": 4}
    assert (
        queue.submit(ids[0], "ada", {"correctness": 5, "format": 4}) == "open"
    )
    with pytest.raises(ValidationError, match="between 0 and 5"):
        queue.submit(ids[0], "ada", {"correctness": 6, "format": 4})


def test_missing_criterion_or_unknown_criterion_rejected(queue_with_run):
    queue, ids = queue_with_run
    with pytest.raises(ValidationError, match="missing criterion"):
        queue.submit(ids[0], "ada", {"correctness": 4})
    with pytest.raises(ValidationError, match="unknown criterion"):
        queue.submit(ids[0], "ada", {"correctness": 4, "format": 4, "nope": 1})


def test_unknown_item_and_wrong_adjudication(queue_with_run):
    queue, ids = queue_with_run
    with pytest.raises(NotFoundError, match="no item"):
        queue.submit("R-999", "ada", {"correctness": 4, "format": 4})
    with pytest.raises(ValidationError, match="does not need adjudication"):
        queue.adjudicate(ids[0], "linus", {"correctness": 3, "format": 4})
    queue.submit(ids[0], "ada", {"correctness": 4, "format": 4})
    queue.submit(ids[0], "grace", {"correctness": 1, "format": 4})
    queue.adjudicate(ids[0], "linus", {"correctness": 3, "format": 4})
    with pytest.raises(ValidationError, match="already adjudicated"):
        queue.submit(ids[0], "ada", {"correctness": 4, "format": 4})


def test_queue_save_and_load_roundtrip(queue_with_run, tmp_path):
    queue, ids = queue_with_run
    queue.submit(ids[0], "ada", {"correctness": 4, "format": 4})
    queue.submit(ids[0], "grace", {"correctness": 4, "format": 4})
    path = tmp_path / "queue.json"
    queue.save(str(path))
    loaded = BlindReviewQueue.load(str(path))
    assert len(loaded) == 6
    assert loaded.final_scores(ids[0]) == {"correctness": 4.0, "format": 4.0}
    assert loaded.open_items()[0].status == "reviewed"
