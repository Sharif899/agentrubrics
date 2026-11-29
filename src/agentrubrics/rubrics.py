"""Versioned rubric definitions.

A rubric is a named, versioned set of weighted criteria. Each criterion is
scored on a 0 to ``scale_max`` scale (default 4). The overall score is the
weight normalised mean of the criteria, on a 0 to 1 scale, and a run passes
when the overall score reaches ``pass_threshold``.

Rubrics are stored as YAML. Every rubric carries a SHA256 content hash of
its canonical form, so a run can pin the exact rubric version it used and
an edit can never silently change a completed evaluation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .errors import ValidationError

DEFAULT_SCALE_MAX = 4
KNOWN_SCORERS = ("exact", "contains", "regex", "numeric", "judge")


def content_hash(payload: dict) -> str:
    """SHA256 of the canonical JSON form of a payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Criterion:
    """One scored dimension of a rubric."""

    id: str
    name: str
    description: str = ""
    weight: float = 1.0
    scale_max: int = DEFAULT_SCALE_MAX
    scorer: str = "exact"
    scorer_options: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValidationError("Criterion id must be a non-empty string.")
        if not self.name or not self.name.strip():
            raise ValidationError(f"Criterion {self.id!r} needs a name.")
        if self.weight <= 0:
            raise ValidationError(
                f"Criterion {self.id!r} weight must be above zero, got {self.weight}."
            )
        if self.scale_max < 1:
            raise ValidationError(
                f"Criterion {self.id!r} scale_max must be at least 1, "
                f"got {self.scale_max}."
            )
        if self.scorer not in KNOWN_SCORERS:
            raise ValidationError(
                f"Criterion {self.id!r} scorer must be one of "
                f"{', '.join(KNOWN_SCORERS)}, got {self.scorer!r}."
            )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "weight": self.weight,
            "scale_max": self.scale_max,
            "scorer": self.scorer,
            "scorer_options": self.scorer_options,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Criterion:
        if not isinstance(data, dict):
            raise ValidationError("Each criterion must be a mapping.")
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            weight=float(data.get("weight", 1.0)),
            scale_max=int(data.get("scale_max", DEFAULT_SCALE_MAX)),
            scorer=str(data.get("scorer", "exact")),
            scorer_options=dict(data.get("scorer_options", {})),
        )


@dataclass(frozen=True)
class Rubric:
    """A versioned set of weighted criteria."""

    name: str
    version: str
    description: str = ""
    pass_threshold: float = 0.6
    criteria: tuple[Criterion, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValidationError("Rubric name must be a non-empty string.")
        if not self.version or not str(self.version).strip():
            raise ValidationError("Rubric version must be a non-empty string.")
        if not 0.0 <= self.pass_threshold <= 1.0:
            raise ValidationError(
                f"pass_threshold must be between 0 and 1, "
                f"got {self.pass_threshold}."
            )
        if not self.criteria:
            raise ValidationError("A rubric needs at least one criterion.")
        ids = [c.id for c in self.criteria]
        if len(set(ids)) != len(ids):
            raise ValidationError(f"Rubric criterion ids must be unique: {ids}.")

    @property
    def content_hash(self) -> str:
        return content_hash(self.to_dict())

    @property
    def total_weight(self) -> float:
        return sum(c.weight for c in self.criteria)

    def criterion(self, criterion_id: str) -> Criterion:
        for item in self.criteria:
            if item.id == criterion_id:
                return item
        raise ValidationError(
            f"Rubric {self.name!r} has no criterion {criterion_id!r}."
        )

    def score(self, criterion_scores: dict[str, float]) -> dict:
        """Aggregate criterion scores (each 0 to its scale_max).

        Returns overall score on a 0 to 1 scale, per-criterion normalised
        scores, and whether the rubric pass threshold is met.
        """
        normalised: dict[str, float] = {}
        weighted = 0.0
        for item in self.criteria:
            if item.id not in criterion_scores:
                raise ValidationError(
                    f"Missing score for criterion {item.id!r}."
                )
            value = float(criterion_scores[item.id])
            if not 0.0 <= value <= item.scale_max:
                raise ValidationError(
                    f"Score for criterion {item.id!r} must be between 0 and "
                    f"{item.scale_max}, got {value}."
                )
            normalised[item.id] = value / item.scale_max
            weighted += item.weight * normalised[item.id]
        overall = weighted / self.total_weight
        return {
            "overall": overall,
            "per_criterion": normalised,
            "passed": overall >= self.pass_threshold,
        }

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": str(self.version),
            "description": self.description,
            "pass_threshold": self.pass_threshold,
            "criteria": [c.to_dict() for c in self.criteria],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Rubric:
        if not isinstance(data, dict):
            raise ValidationError("A rubric must be a mapping.")
        raw_criteria = data.get("criteria")
        if not isinstance(raw_criteria, list) or not raw_criteria:
            raise ValidationError("A rubric needs a non-empty criteria list.")
        return cls(
            name=str(data.get("name", "")),
            version=str(data.get("version", "")),
            description=str(data.get("description", "")),
            pass_threshold=float(data.get("pass_threshold", 0.6)),
            criteria=tuple(Criterion.from_dict(c) for c in raw_criteria),
        )


def load_rubric(path: str) -> Rubric:
    """Load a rubric from a YAML file."""
    import yaml

    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        raise ValidationError(f"Rubric file {path!r} is empty.")
    return Rubric.from_dict(data)


def dump_rubric_yaml(rubric: Rubric) -> str:
    """Serialise a rubric to YAML text."""
    import yaml

    return yaml.safe_dump(rubric.to_dict(), sort_keys=False)
