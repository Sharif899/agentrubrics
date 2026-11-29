"""Evaluation datasets.

A dataset is a named, versioned list of tasks. Each task carries a prompt,
an optional reference answer, an optional category (including adversarial
categories), and free-form metadata. Datasets load from local JSONL or CSV
files, or from the Hugging Face Hub through the ``datasets`` library.

Every dataset carries a SHA256 content hash of its canonical form, so a run
can pin the exact dataset version it used.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field

from .errors import ConfigurationError, ValidationError
from .rubrics import content_hash


@dataclass(frozen=True)
class EvalTask:
    """One evaluation task."""

    id: str
    prompt: str
    reference: str | None = None
    category: str | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValidationError("Task id must be a non-empty string.")
        if not self.prompt or not self.prompt.strip():
            raise ValidationError(f"Task {self.id!r} needs a prompt.")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "reference": self.reference,
            "category": self.category,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> EvalTask:
        if not isinstance(data, dict):
            raise ValidationError("Each task must be a mapping.")
        metadata = data.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValidationError(f"Task {data.get('id')!r} metadata must be a mapping.")
        return cls(
            id=str(data.get("id", "")),
            prompt=str(data.get("prompt", "")),
            reference=(
                None if data.get("reference") is None else str(data["reference"])
            ),
            category=(
                None if data.get("category") is None else str(data["category"])
            ),
            metadata=metadata,
        )


@dataclass
class EvalDataset:
    """A versioned list of evaluation tasks."""

    name: str
    version: str
    tasks: list[EvalTask]
    source: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValidationError("Dataset name must be a non-empty string.")
        if not self.tasks:
            raise ValidationError("A dataset needs at least one task.")
        ids = [t.id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValidationError(f"Dataset task ids must be unique: {ids}.")

    @property
    def content_hash(self) -> str:
        return content_hash(self.to_dict())

    def __len__(self) -> int:
        return len(self.tasks)

    def task_by_id(self, task_id: str) -> EvalTask:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise ValidationError(f"Dataset {self.name!r} has no task {task_id!r}.")

    def filter(self, category: str | None = None) -> EvalDataset:
        """Return a new dataset with only tasks in the given category."""
        if category is None:
            return self
        kept = [t for t in self.tasks if t.category == category]
        return EvalDataset(
            name=self.name,
            version=self.version,
            tasks=kept,
            source=self.source,
        )

    def categories(self) -> list[str]:
        seen: list[str] = []
        for task in self.tasks:
            if task.category and task.category not in seen:
                seen.append(task.category)
        return seen

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": str(self.version),
            "source": self.source,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, data: dict) -> EvalDataset:
        if not isinstance(data, dict):
            raise ValidationError("A dataset must be a mapping.")
        raw_tasks = data.get("tasks")
        if not isinstance(raw_tasks, list) or not raw_tasks:
            raise ValidationError("A dataset needs a non-empty tasks list.")
        return cls(
            name=str(data.get("name", "")),
            version=str(data.get("version", "")),
            tasks=[EvalTask.from_dict(t) for t in raw_tasks],
            source=str(data.get("source", "")),
        )


def _tasks_from_jsonl(path: str) -> list[EvalTask]:
    tasks: list[EvalTask] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValidationError(f"{path} line {number} is not valid JSON: {exc}")
            tasks.append(EvalTask.from_dict(data))
    return tasks


def _tasks_from_csv(path: str) -> list[EvalTask]:
    tasks: list[EvalTask] = []
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "id" not in reader.fieldnames:
            raise ValidationError(f"{path} needs at least id and prompt columns.")
        if "prompt" not in reader.fieldnames:
            raise ValidationError(f"{path} needs at least id and prompt columns.")
        for row in reader:
            data = {
                "id": row.get("id", ""),
                "prompt": row.get("prompt", ""),
                "reference": row.get("reference") or None,
                "category": row.get("category") or None,
            }
            tasks.append(EvalTask.from_dict(data))
    return tasks


def load_dataset(path: str, name: str | None = None, version: str = "1.0") -> EvalDataset:
    """Load a dataset from a local .jsonl or .csv file."""
    lowered = path.lower()
    if lowered.endswith(".jsonl"):
        tasks = _tasks_from_jsonl(path)
    elif lowered.endswith(".csv"):
        tasks = _tasks_from_csv(path)
    else:
        raise ValidationError(
            f"Unsupported dataset file {path!r}: use .jsonl or .csv."
        )
    if not tasks:
        raise ValidationError(f"Dataset file {path!r} has no tasks.")
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return EvalDataset(
        name=name or stem,
        version=version,
        tasks=tasks,
        source=f"file:{path}",
    )


def load_hf_dataset(
    repo: str,
    split: str = "test",
    prompt_field: str = "prompt",
    reference_field: str | None = None,
    category_field: str | None = None,
    limit: int | None = None,
    name: str | None = None,
    version: str = "1.0",
) -> EvalDataset:
    """Load a dataset from the Hugging Face Hub.

    ``repo`` is a Hub dataset id such as ``"gsm8k"`` (with the ``main``
    config) or a config can be given as ``"repo:config"``. Rows are mapped
    to tasks with the given field names. The ``datasets`` package is
    imported lazily, so the rest of the library works without it.
    """
    try:
        from datasets import load_dataset as hf_load
    except ImportError as exc:
        raise ConfigurationError(
            "The 'datasets' package is required to load from the Hugging "
            "Face Hub. Install it with: pip install datasets"
        ) from exc
    if ":" in repo:
        repo_id, config = repo.split(":", 1)
        rows = hf_load(repo_id, config, split=split)
    else:
        rows = hf_load(repo, split=split)
    tasks: list[EvalTask] = []
    for index, row in enumerate(rows):
        if limit is not None and index >= limit:
            break
        if prompt_field not in row:
            raise ValidationError(
                f"Hub dataset {repo!r} has no field {prompt_field!r}."
            )
        reference = None
        if reference_field and row.get(reference_field) is not None:
            reference = str(row[reference_field])
        category = None
        if category_field and row.get(category_field) is not None:
            category = str(row[category_field])
        tasks.append(
            EvalTask(
                id=f"{repo}-{split}-{index}",
                prompt=str(row[prompt_field]),
                reference=reference,
                category=category,
            )
        )
    if not tasks:
        raise ValidationError(f"Hub dataset {repo!r} split {split!r} is empty.")
    return EvalDataset(
        name=name or repo,
        version=version,
        tasks=tasks,
        source=f"hf:{repo}:{split}",
    )
