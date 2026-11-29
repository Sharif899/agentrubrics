"""Deterministic scorers.

Every scorer takes a task and an agent answer and returns a score on a
0 to 1 scale. No model call is involved, so these scores are exact and
reproducible. A scorer may take options from a rubric criterion, for
example a regex pattern or a numeric tolerance.
"""

from __future__ import annotations

import re

from .datasets import EvalTask
from .errors import ValidationError

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _normalise(text: str) -> str:
    return " ".join(str(text).strip().casefold().split())


def _reference(task: EvalTask) -> str:
    if task.reference is None:
        raise ValidationError(
            f"Task {task.id!r} has no reference answer, so it cannot be "
            "scored with a deterministic scorer."
        )
    return task.reference


def exact_match(task: EvalTask, answer: str, options: dict | None = None) -> float:
    """1.0 when the answer equals the reference after normalisation."""
    return 1.0 if _normalise(answer) == _normalise(_reference(task)) else 0.0


def contains(task: EvalTask, answer: str, options: dict | None = None) -> float:
    """1.0 when the normalised answer contains the normalised reference."""
    return 1.0 if _normalise(_reference(task)) in _normalise(answer) else 0.0


def regex_match(task: EvalTask, answer: str, options: dict | None = None) -> float:
    """1.0 when the answer matches a regex pattern.

    The pattern comes from ``options["pattern"]`` or, when absent, from
    the task reference itself.
    """
    pattern = (options or {}).get("pattern") or _reference(task)
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ValidationError(f"Invalid regex pattern {pattern!r}: {exc}") from exc
    return 1.0 if compiled.search(answer) else 0.0


def numeric(task: EvalTask, answer: str, options: dict | None = None) -> float:
    """1.0 when the first number in the answer equals the reference number.

    Comparison uses an absolute tolerance from ``options["tolerance"]``
    (default 1e-6), so ``2.5`` and ``2.50`` score the same.
    """
    tolerance = float((options or {}).get("tolerance", 1e-6))
    try:
        expected = float(_reference(task))
    except ValueError as exc:
        raise ValidationError(
            f"Task {task.id!r} reference {_reference(task)!r} is not a number."
        ) from exc
    match = _NUMBER_RE.search(answer)
    if match is None:
        return 0.0
    return 1.0 if abs(float(match.group(0)) - expected) <= tolerance else 0.0


SCORERS = {
    "exact": exact_match,
    "contains": contains,
    "regex": regex_match,
    "numeric": numeric,
}


def get_scorer(name: str):
    """Return the deterministic scorer registered under ``name``."""
    if name == "judge":
        raise ValidationError(
            "The 'judge' scorer needs an LLMJudge; it is not a "
            "deterministic scorer. Pass it to the runner with a judge."
        )
    try:
        return SCORERS[name]
    except KeyError as exc:
        raise ValidationError(
            f"Unknown scorer {name!r}. Known scorers: "
            f"{', '.join(sorted(SCORERS))}, judge."
        ) from exc


def score_with(task: EvalTask, answer: str, scorer: str, options: dict | None = None) -> float:
    """Score one answer with a named deterministic scorer."""
    return get_scorer(scorer)(task, answer, options)
