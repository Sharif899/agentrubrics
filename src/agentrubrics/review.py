"""Blind human review with adjudication.

A run's results enter a review queue behind blind labels (``R-001`` and
so on). Reviewers see the task, the answer, the trace, and each
criterion's scale, but never the agent name or model, so a known model
cannot get the benefit of the doubt. Two reviewers score each item;
when their scores for any criterion spread by more than one point, the
item needs adjudication and an adjudicator's scores settle it. The
review history is append only: a submitted review is never edited or
deleted.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .errors import NotFoundError, ValidationError
from .runner import RunResult

DEFAULT_SCALE_MAX = 4
DISAGREEMENT_THRESHOLD = 1.0


@dataclass
class BlindItem:
    """What a reviewer sees: no agent name, no model."""

    item_id: str
    task_id: str
    answer: str
    trace: list[str]
    criterion_ids: list[str]
    scales: dict[str, int]
    status: str
    review_count: int


@dataclass
class Review:
    """One submitted review. Append only."""

    reviewer: str
    scores: dict[str, float]
    notes: str = ""
    submitted_at: str = ""

    def to_dict(self) -> dict:
        return {
            "reviewer": self.reviewer,
            "scores": self.scores,
            "notes": self.notes,
            "submitted_at": self.submitted_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Review:
        return cls(
            reviewer=str(data["reviewer"]),
            scores={str(k): float(v) for k, v in data["scores"].items()},
            notes=str(data.get("notes", "")),
            submitted_at=str(data.get("submitted_at", "")),
        )


@dataclass
class _StoredItem:
    item_id: str
    task_id: str
    answer: str
    trace: list[str]
    criterion_ids: list[str]
    scales: dict[str, int]
    agent_name: str
    model: str
    status: str = "open"
    reviews: list[Review] = field(default_factory=list)
    adjudication: Review | None = None

    def blind(self) -> BlindItem:
        return BlindItem(
            item_id=self.item_id,
            task_id=self.task_id,
            answer=self.answer,
            trace=self.trace,
            criterion_ids=list(self.criterion_ids),
            scales=dict(self.scales),
            status=self.status,
            review_count=len(self.reviews),
        )

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "task_id": self.task_id,
            "answer": self.answer,
            "trace": self.trace,
            "criterion_ids": self.criterion_ids,
            "scales": self.scales,
            "agent_name": self.agent_name,
            "model": self.model,
            "status": self.status,
            "reviews": [r.to_dict() for r in self.reviews],
            "adjudication": (
                self.adjudication.to_dict() if self.adjudication else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> _StoredItem:
        scales = {
            str(k): int(v) for k, v in data.get("scales", {}).items()
        }
        return cls(
            item_id=str(data["item_id"]),
            task_id=str(data["task_id"]),
            answer=str(data.get("answer", "")),
            trace=list(data.get("trace", [])),
            criterion_ids=list(data.get("criterion_ids", [])),
            scales=scales,
            agent_name=str(data.get("agent_name", "")),
            model=str(data.get("model", "")),
            status=str(data.get("status", "open")),
            reviews=[Review.from_dict(r) for r in data.get("reviews", [])],
            adjudication=(
                Review.from_dict(data["adjudication"])
                if data.get("adjudication")
                else None
            ),
        )


class BlindReviewQueue:
    """A blind review queue for one or more runs."""

    def __init__(self) -> None:
        self._items: dict[str, _StoredItem] = {}
        self._counter = 0

    def __len__(self) -> int:
        return len(self._items)

    def add_run(
        self,
        run: RunResult,
        scales: dict[str, int] | None = None,
    ) -> list[str]:
        """Add every result of a run to the queue. Returns the blind ids.

        ``scales`` maps criterion ids to their scale maxima. When it is
        not given, every criterion is scored on the default 0 to 4 scale.
        """
        ids: list[str] = []
        for result in run.results:
            self._counter += 1
            item_id = f"R-{self._counter:03d}"
            criterion_ids = sorted(result.criterion_scores)
            item_scales = {
                criterion_id: (scales or {}).get(
                    criterion_id, DEFAULT_SCALE_MAX
                )
                for criterion_id in criterion_ids
            }
            self._items[item_id] = _StoredItem(
                item_id=item_id,
                task_id=result.task_id,
                answer=result.answer,
                trace=result.trace,
                criterion_ids=criterion_ids,
                scales=item_scales,
                agent_name=run.agent_name,
                model=run.model,
            )
            ids.append(item_id)
        return ids

    def open_items(self) -> list[BlindItem]:
        return [item.blind() for item in self._items.values()]

    def _get(self, item_id: str) -> _StoredItem:
        try:
            return self._items[item_id]
        except KeyError as exc:
            raise NotFoundError(f"Review queue has no item {item_id!r}.") from exc

    def _check_scores(
        self, item: _StoredItem, scores: dict[str, float]
    ) -> dict[str, float]:
        for criterion_id in item.criterion_ids:
            if criterion_id not in scores:
                raise ValidationError(
                    f"Scores for {item.item_id!r} are missing criterion "
                    f"{criterion_id!r}."
                )
        checked: dict[str, float] = {}
        for criterion_id, value in scores.items():
            if criterion_id not in item.criterion_ids:
                raise ValidationError(
                    f"Scores for {item.item_id!r} name unknown criterion "
                    f"{criterion_id!r}."
                )
            scale_max = item.scales[criterion_id]
            if not 0.0 <= float(value) <= scale_max:
                raise ValidationError(
                    f"Score for {criterion_id!r} must be between 0 and "
                    f"{scale_max}, got {value}."
                )
            checked[criterion_id] = float(value)
        return checked

    def submit(
        self,
        item_id: str,
        reviewer: str,
        scores: dict[str, float],
        notes: str = "",
    ) -> str:
        """Submit one review. Returns the new item status.

        Statuses: ``open`` (fewer than two reviews), ``reviewed``
        (two or more agreeing reviews), ``needs_adjudication`` (reviews
        that disagree), ``adjudicated``.
        """
        item = self._get(item_id)
        if item.status == "adjudicated":
            raise ValidationError(f"Item {item_id!r} is already adjudicated.")
        if not reviewer or not reviewer.strip():
            raise ValidationError("A review needs a reviewer name.")
        checked = self._check_scores(item, scores)
        item.reviews.append(
            Review(
                reviewer=reviewer,
                scores=checked,
                notes=notes,
                submitted_at=datetime.now(UTC).isoformat(),
            )
        )
        if len(item.reviews) >= 2:
            item.status = (
                "needs_adjudication"
                if self._disagree(item)
                else "reviewed"
            )
        return item.status

    @staticmethod
    def _disagree(item: _StoredItem) -> bool:
        """True when reviews for any criterion spread past the threshold."""
        for criterion_id in item.criterion_ids:
            values = [r.scores[criterion_id] for r in item.reviews]
            if max(values) - min(values) > DISAGREEMENT_THRESHOLD:
                return True
        return False

    def adjudicate(
        self,
        item_id: str,
        adjudicator: str,
        scores: dict[str, float],
    ) -> str:
        """Settle a disputed item with an adjudicator's scores."""
        item = self._get(item_id)
        if item.status != "needs_adjudication":
            raise ValidationError(
                f"Item {item_id!r} does not need adjudication "
                f"(status is {item.status!r})."
            )
        checked = self._check_scores(item, scores)
        item.adjudication = Review(
            reviewer=adjudicator,
            scores=checked,
            notes="adjudication",
            submitted_at=datetime.now(UTC).isoformat(),
        )
        item.status = "adjudicated"
        return item.status

    def final_scores(self, item_id: str) -> dict[str, float] | None:
        """Settled scores for an item, or None while it is still open.

        Adjudicated items use the adjudicator's scores. Reviewed items
        use the per-criterion median of the submitted reviews.
        """
        item = self._get(item_id)
        if item.adjudication is not None:
            return dict(item.adjudication.scores)
        if item.status != "reviewed":
            return None
        return {
            criterion_id: float(
                statistics.median(
                    [r.scores[criterion_id] for r in item.reviews]
                )
            )
            for criterion_id in item.criterion_ids
        }

    def to_dict(self) -> dict:
        return {
            "counter": self._counter,
            "items": [item.to_dict() for item in self._items.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> BlindReviewQueue:
        queue = cls()
        queue._counter = int(data.get("counter", 0))
        for raw in data.get("items", []):
            item = _StoredItem.from_dict(raw)
            queue._items[item.item_id] = item
        return queue

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str) -> BlindReviewQueue:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
