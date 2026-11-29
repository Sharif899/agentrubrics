"""Deterministic scorers: exact, contains, regex, numeric."""

import pytest

from agentrubrics.datasets import EvalTask
from agentrubrics.errors import ValidationError
from agentrubrics.scorers import (
    contains,
    exact_match,
    get_scorer,
    numeric,
    regex_match,
    score_with,
)


def _task(reference: str, **extra) -> EvalTask:
    return EvalTask(id="t", prompt="p", reference=reference, **extra)


def test_exact_match_ignores_case_and_whitespace():
    task = _task("  The Answer ")
    assert exact_match(task, "the   answer") == 1.0
    assert exact_match(task, "a different answer") == 0.0


def test_exact_match_needs_a_reference():
    task = EvalTask(id="t", prompt="p", reference=None)
    with pytest.raises(ValidationError, match="no reference"):
        exact_match(task, "anything")


def test_contains_finds_reference_inside_longer_answer():
    task = _task("Paris")
    assert contains(task, "The capital is Paris, in France.") == 1.0
    assert contains(task, "The capital is London.") == 0.0


def test_regex_uses_pattern_option():
    task = _task("unused")
    assert regex_match(task, "42", {"pattern": r"^\d+$"}) == 1.0
    assert regex_match(task, "4.2", {"pattern": r"^\d+$"}) == 0.0


def test_regex_falls_back_to_reference_as_pattern():
    task = _task(r"^yes|no$")
    assert regex_match(task, "yes") == 1.0
    assert regex_match(task, "maybe") == 0.0


def test_regex_bad_pattern_is_an_error():
    task = _task("x")
    with pytest.raises(ValidationError, match="Invalid regex"):
        regex_match(task, "x", {"pattern": "([bad"})


def test_numeric_tolerates_decimal_spelling():
    task = _task("2.5")
    assert numeric(task, "The answer is 2.50.") == 1.0
    assert numeric(task, "The answer is 2.51.") == 0.0
    assert numeric(task, "No number here.") == 0.0


def test_numeric_tolerance_option():
    task = _task("100")
    assert numeric(task, "100.05", {"tolerance": 0.1}) == 1.0
    assert numeric(task, "100.05", {"tolerance": 0.01}) == 0.0


def test_numeric_non_numeric_reference_is_an_error():
    task = _task("banana")
    with pytest.raises(ValidationError, match="not a number"):
        numeric(task, "banana")


def test_get_scorer_and_score_with():
    assert get_scorer("exact") is exact_match
    assert score_with(_task("4"), "4", "exact") == 1.0
    with pytest.raises(ValidationError, match="Unknown scorer"):
        get_scorer("magic")
    with pytest.raises(ValidationError, match="needs an LLMJudge"):
        get_scorer("judge")
