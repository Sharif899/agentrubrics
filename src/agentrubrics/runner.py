"""Running an evaluation.

``run_eval`` takes a dataset, a rubric, and an agent, scores every task,
and returns a RunResult with per-task scores and aggregates. A run pins
the dataset and rubric content hashes, the agent name and model, and
timestamps, so a saved run is a complete record of what was evaluated
and how. Agent failures are recorded on the task, never hidden.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

from .agents import Agent, AgentResult
from .datasets import EvalDataset
from .errors import ValidationError
from .judge import LLMJudge
from .rubrics import Rubric
from .scorers import get_scorer


@dataclass
class TaskResult:
    """The scored outcome for one task."""

    task_id: str
    category: str | None
    answer: str
    trace: list[str]
    criterion_scores: dict[str, float]
    overall: float
    passed: bool
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "answer": self.answer,
            "trace": self.trace,
            "criterion_scores": self.criterion_scores,
            "overall": self.overall,
            "passed": self.passed,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TaskResult:
        return cls(
            task_id=str(data["task_id"]),
            category=data.get("category"),
            answer=str(data.get("answer", "")),
            trace=list(data.get("trace", [])),
            criterion_scores={
                str(k): float(v) for k, v in data.get("criterion_scores", {}).items()
            },
            overall=float(data.get("overall", 0.0)),
            passed=bool(data.get("passed", False)),
            error=data.get("error"),
        )


@dataclass
class RunResult:
    """The complete, saved record of one evaluation run."""

    dataset_name: str
    dataset_hash: str
    rubric_name: str
    rubric_hash: str
    agent_name: str
    model: str
    results: list[TaskResult]
    started_at: str
    finished_at: str
    pass_threshold: float = 0.6

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def overall_mean(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.overall for r in self.results) / len(self.results)

    @property
    def pass_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    def per_criterion_mean(self) -> dict[str, float]:
        means: dict[str, float] = {}
        if not self.results:
            return means
        ids = list(self.results[0].criterion_scores)
        for criterion_id in ids:
            values = [
                r.criterion_scores[criterion_id]
                for r in self.results
                if criterion_id in r.criterion_scores
            ]
            if values:
                means[criterion_id] = sum(values) / len(values)
        return means

    def per_category_mean(self) -> dict[str, float]:
        totals: dict[str, list[float]] = {}
        for result in self.results:
            key = result.category or "uncategorised"
            totals.setdefault(key, []).append(result.overall)
        return {k: sum(v) / len(v) for k, v in totals.items()}

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "dataset_hash": self.dataset_hash,
            "rubric_name": self.rubric_name,
            "rubric_hash": self.rubric_hash,
            "agent_name": self.agent_name,
            "model": self.model,
            "pass_threshold": self.pass_threshold,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "overall_mean": self.overall_mean,
            "pass_rate": self.pass_rate,
            "per_criterion_mean": self.per_criterion_mean(),
            "per_category_mean": self.per_category_mean(),
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict) -> RunResult:
        return cls(
            dataset_name=str(data["dataset_name"]),
            dataset_hash=str(data["dataset_hash"]),
            rubric_name=str(data["rubric_name"]),
            rubric_hash=str(data["rubric_hash"]),
            agent_name=str(data["agent_name"]),
            model=str(data.get("model", "")),
            results=[TaskResult.from_dict(r) for r in data.get("results", [])],
            started_at=str(data.get("started_at", "")),
            finished_at=str(data.get("finished_at", "")),
            pass_threshold=float(data.get("pass_threshold", 0.6)),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str) -> RunResult:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def run_eval(
    dataset: EvalDataset,
    rubric: Rubric,
    agent: Agent,
    scorer_map: dict[str, str] | None = None,
    judge: LLMJudge | None = None,
    max_tasks: int | None = None,
) -> RunResult:
    """Run every task in ``dataset`` through ``agent`` and score it.

    ``scorer_map`` names the scorer for each criterion id: a deterministic
    scorer (``exact``, ``contains``, ``regex``, ``numeric``) or ``judge``.
    Criteria without an entry default to the scorer named on the
    criterion itself. A ``judge`` entry needs an LLMJudge.
    """
    mapping: dict[str, str] = {}
    for criterion in rubric.criteria:
        mapping[criterion.id] = criterion.scorer
    if scorer_map:
        for criterion_id, scorer in scorer_map.items():
            rubric.criterion(criterion_id)
            mapping[criterion_id] = scorer
    for criterion_id, scorer in mapping.items():
        if scorer == "judge" and judge is None:
            raise ValidationError(
                f"Criterion {criterion_id!r} uses the judge scorer, but no "
                "LLMJudge was given to run_eval."
            )
        if scorer != "judge":
            get_scorer(scorer)

    agent_name = getattr(agent, "name", type(agent).__name__)
    model_id = getattr(agent, "model_id", "")
    started_at = _utcnow()
    results: list[TaskResult] = []
    tasks = dataset.tasks[:max_tasks] if max_tasks is not None else dataset.tasks
    for task in tasks:
        try:
            outcome: AgentResult = agent(task)
            answer = outcome.answer
            trace = outcome.trace
            error = None
        except Exception as exc:  # noqa: BLE001
            # Any agent failure is recorded on the task, never hidden.
            answer = ""
            trace = []
            error = f"{type(exc).__name__}: {exc}"
        criterion_scores: dict[str, float] = {}
        if error is None:
            for criterion in rubric.criteria:
                scorer_name = mapping[criterion.id]
                if scorer_name == "judge":
                    assert judge is not None
                    graded = judge.grade(task, answer, criterion)
                    criterion_scores[criterion.id] = float(graded.score)
                else:
                    scorer = get_scorer(scorer_name)
                    value = scorer(task, answer, criterion.scorer_options)
                    criterion_scores[criterion.id] = value * criterion.scale_max
            aggregate = rubric.score(criterion_scores)
            overall = aggregate["overall"]
            passed = aggregate["passed"]
        else:
            for criterion in rubric.criteria:
                criterion_scores[criterion.id] = 0.0
            overall = 0.0
            passed = False
        results.append(
            TaskResult(
                task_id=task.id,
                category=task.category,
                answer=answer,
                trace=trace,
                criterion_scores=criterion_scores,
                overall=overall,
                passed=passed,
                error=error,
            )
        )
    return RunResult(
        dataset_name=dataset.name,
        dataset_hash=dataset.content_hash,
        rubric_name=rubric.name,
        rubric_hash=rubric.content_hash,
        agent_name=agent_name,
        model=model_id,
        results=results,
        started_at=started_at,
        finished_at=_utcnow(),
        pass_threshold=rubric.pass_threshold,
    )
