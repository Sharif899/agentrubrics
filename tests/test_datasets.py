"""Dataset loading from JSONL, CSV, and the Hugging Face Hub."""

import json
import sys
import types

import pytest

from agentrubrics.datasets import EvalDataset, load_dataset, load_hf_dataset
from agentrubrics.errors import ConfigurationError, ValidationError


def test_load_quickstart_dataset(examples_dir):
    dataset = load_dataset(str(examples_dir / "quickstart_dataset.jsonl"))
    assert dataset.name == "quickstart_dataset"
    assert len(dataset) == 6
    assert dataset.task_by_id("math-4").reference == "2.5"


def test_jsonl_roundtrip_and_hash(tmp_path, sample_tasks):
    path = tmp_path / "data.jsonl"
    path.write_text(
        "\n".join(json.dumps(t) for t in sample_tasks), encoding="utf-8"
    )
    first = load_dataset(str(path))
    second = load_dataset(str(path))
    assert first.content_hash == second.content_hash
    assert first.task_by_id("t2").category == "math"
    assert first.categories() == ["math"]


def test_csv_load(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text(
        "id,prompt,reference,category\n"
        "a1,What is 1 + 1?,2,\n"
        "a2,What is 2 + 2?,4,math\n",
        encoding="utf-8",
    )
    dataset = load_dataset(str(path))
    assert len(dataset) == 2
    assert dataset.task_by_id("a1").reference == "2"
    assert dataset.task_by_id("a1").category is None
    assert dataset.task_by_id("a2").category == "math"


def test_duplicate_task_ids_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        '{"id": "x", "prompt": "one"}\n{"id": "x", "prompt": "two"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="unique"):
        load_dataset(str(path))


def test_empty_file_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValidationError, match="no tasks"):
        load_dataset(str(path))


def test_broken_json_line_names_the_line(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": "ok", "prompt": "fine"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValidationError, match="line 2"):
        load_dataset(str(path))


def test_unsupported_extension_rejected(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("hello", encoding="utf-8")
    with pytest.raises(ValidationError, match="Unsupported"):
        load_dataset(str(path))


def test_csv_without_prompt_column_rejected(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("id,reference\nx,2\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="prompt"):
        load_dataset(str(path))


def test_filter_by_category(tmp_path, sample_tasks):
    dataset = EvalDataset.from_dict(
        {"name": "d", "version": "1", "tasks": sample_tasks}
    )
    maths = dataset.filter("math")
    assert len(maths) == 1
    assert maths.task_by_id("t2").prompt == "What is 3 * 3?"
    with pytest.raises(ValidationError, match="at least one task"):
        dataset.filter("no-such-category")


def test_task_by_id_unknown_rejected(sample_tasks):
    dataset = EvalDataset.from_dict(
        {"name": "d", "version": "1", "tasks": sample_tasks}
    )
    with pytest.raises(ValidationError, match="no task"):
        dataset.task_by_id("missing")


def test_hf_load_maps_rows(monkeypatch):
    rows = [
        {"question": "What is 1 + 1?", "answer": "2", "topic": "math"},
        {"question": "What is 2 + 2?", "answer": "4", "topic": "math"},
    ]
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: rows
    monkeypatch.setitem(sys.modules, "datasets", fake)
    dataset = load_hf_dataset(
        "fake/repo",
        split="test",
        prompt_field="question",
        reference_field="answer",
        category_field="topic",
    )
    assert dataset.source == "hf:fake/repo:test"
    assert [t.id for t in dataset.tasks] == [
        "fake/repo-test-0",
        "fake/repo-test-1",
    ]
    assert dataset.task_by_id("fake/repo-test-1").reference == "4"
    assert dataset.task_by_id("fake/repo-test-1").category == "math"


def test_hf_load_limit_and_missing_field(monkeypatch):
    rows = [{"prompt": "p1"}, {"prompt": "p2"}, {"prompt": "p3"}]
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: rows
    monkeypatch.setitem(sys.modules, "datasets", fake)
    limited = load_hf_dataset("fake/repo", limit=2)
    assert len(limited) == 2
    with pytest.raises(ValidationError, match="no field"):
        load_hf_dataset("fake/repo", prompt_field="missing")


def test_hf_load_without_datasets_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    # A None entry makes the lazy import fail like a missing package.
    with pytest.raises(ConfigurationError, match="datasets"):
        load_hf_dataset("fake/repo")
