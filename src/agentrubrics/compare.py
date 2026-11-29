"""Comparing runs and exporting leaderboards.

``compare_runs`` takes two or more runs of the same dataset and rubric
and ranks the agents by overall mean score. The leaderboard reports the
overall score, the pass rate, the per-criterion means, and the
per-category means for every run, and exports as Markdown (for a README
or a pull request) and JSON (for machines).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .errors import ValidationError
from .runner import RunResult


@dataclass
class LeaderboardRow:
    """One agent's aggregate result on a dataset and rubric."""

    agent: str
    model: str
    overall: float
    pass_rate: float
    n: int
    per_criterion: dict[str, float] = field(default_factory=dict)
    per_category: dict[str, float] = field(default_factory=dict)


@dataclass
class Leaderboard:
    """A ranked comparison of runs on one dataset and rubric."""

    dataset_name: str
    rubric_name: str
    rows: list[LeaderboardRow]

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "rubric_name": self.rubric_name,
            "rows": [
                {
                    "agent": row.agent,
                    "model": row.model,
                    "overall": row.overall,
                    "pass_rate": row.pass_rate,
                    "n": row.n,
                    "per_criterion": row.per_criterion,
                    "per_category": row.per_category,
                }
                for row in self.rows
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self) -> str:
        criterion_ids: list[str] = []
        for row in self.rows:
            for criterion_id in row.per_criterion:
                if criterion_id not in criterion_ids:
                    criterion_ids.append(criterion_id)
        header = ["Agent", "Model", "Overall", "Pass rate", "n"] + criterion_ids
        lines = [
            f"# Leaderboard: {self.dataset_name} / {self.rubric_name}",
            "",
            "| " + " | ".join(header) + " |",
            "|" + "---|" * len(header),
        ]
        for row in self.rows:
            cells = [
                row.agent,
                row.model or "-",
                f"{row.overall:.3f}",
                f"{row.pass_rate:.1%}",
                str(row.n),
            ]
            for criterion_id in criterion_ids:
                value = row.per_criterion.get(criterion_id)
                cells.append(f"{value:.2f}" if value is not None else "-")
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"


def compare_runs(runs: list[RunResult]) -> Leaderboard:
    """Rank two or more runs of the same dataset and rubric."""
    if len(runs) < 2:
        raise ValidationError("Comparing needs at least two runs.")
    dataset_names = {run.dataset_name for run in runs}
    rubric_names = {run.rubric_name for run in runs}
    if len(dataset_names) != 1 or len(rubric_names) != 1:
        raise ValidationError(
            "Compared runs must share one dataset and one rubric. Got "
            f"datasets {sorted(dataset_names)} and rubrics "
            f"{sorted(rubric_names)}."
        )
    rows = [
        LeaderboardRow(
            agent=run.agent_name,
            model=run.model,
            overall=run.overall_mean,
            pass_rate=run.pass_rate,
            n=run.n,
            per_criterion=run.per_criterion_mean(),
            per_category=run.per_category_mean(),
        )
        for run in runs
    ]
    rows.sort(key=lambda row: (-row.overall, -row.pass_rate, row.agent))
    return Leaderboard(
        dataset_name=runs[0].dataset_name,
        rubric_name=runs[0].rubric_name,
        rows=rows,
    )
