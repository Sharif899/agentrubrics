"""Rubric loading, validation, hashing, and score aggregation."""

import pytest

from agentrubrics.errors import ValidationError
from agentrubrics.rubrics import Criterion, Rubric, content_hash, load_rubric


def test_load_quickstart_rubric(examples_dir):
    rubric = load_rubric(str(examples_dir / "quickstart_rubric.yaml"))
    assert rubric.name == "quickstart-math"
    assert rubric.version == "1.0"
    assert [c.id for c in rubric.criteria] == ["correctness", "format"]
    assert rubric.criterion("correctness").scorer == "numeric"
    assert rubric.criterion("format").scorer_options["pattern"] == r"^-?\d+(\.\d+)?$"


def test_hash_is_stable_across_key_order(sample_rubric_dict):
    first = Rubric.from_dict(sample_rubric_dict)
    reordered = dict(reversed(list(sample_rubric_dict.items())))
    second = Rubric.from_dict(reordered)
    assert first.content_hash == second.content_hash
    assert len(first.content_hash) == 64


def test_hash_changes_when_a_weight_changes(sample_rubric_dict):
    first = Rubric.from_dict(sample_rubric_dict)
    changed = {
        **sample_rubric_dict,
        "criteria": [
            {**sample_rubric_dict["criteria"][0], "weight": 3.0},
            sample_rubric_dict["criteria"][1],
        ],
    }
    assert Rubric.from_dict(changed).content_hash != first.content_hash


def test_weighted_score_uses_weights(sample_rubric_dict):
    rubric = Rubric.from_dict(sample_rubric_dict)
    # correctness 4/4 at weight 2, format 0/4 at weight 1 -> (2*1 + 1*0)/3.
    result = rubric.score({"correctness": 4, "format": 0})
    assert result["overall"] == pytest.approx(2 / 3)
    assert result["per_criterion"] == {"correctness": 1.0, "format": 0.0}
    assert result["passed"] is True


def test_pass_threshold_is_a_boundary(sample_rubric_dict):
    rubric = Rubric.from_dict({**sample_rubric_dict, "pass_threshold": 2 / 3})
    assert rubric.score({"correctness": 4, "format": 0})["passed"] is True
    assert rubric.score({"correctness": 3, "format": 0})["passed"] is False


def test_missing_criterion_score_is_an_error(sample_rubric_dict):
    rubric = Rubric.from_dict(sample_rubric_dict)
    with pytest.raises(ValidationError, match="Missing score"):
        rubric.score({"correctness": 4})


def test_out_of_range_score_is_an_error(sample_rubric_dict):
    rubric = Rubric.from_dict(sample_rubric_dict)
    with pytest.raises(ValidationError, match="between 0 and 4"):
        rubric.score({"correctness": 5, "format": 4})


@pytest.mark.parametrize(
    "change",
    [
        {"criteria": []},
        {"pass_threshold": 1.5},
        {"pass_threshold": -0.1},
        {"name": ""},
        {"version": ""},
    ],
)
def test_invalid_rubric_fields_rejected(sample_rubric_dict, change):
    with pytest.raises(ValidationError):
        Rubric.from_dict({**sample_rubric_dict, **change})


def test_duplicate_criterion_ids_rejected(sample_rubric_dict):
    duplicate = {
        **sample_rubric_dict,
        "criteria": [
            sample_rubric_dict["criteria"][0],
            sample_rubric_dict["criteria"][0],
        ],
    }
    with pytest.raises(ValidationError, match="unique"):
        Rubric.from_dict(duplicate)


@pytest.mark.parametrize(
    "field,value",
    [
        ("weight", 0),
        ("weight", -1),
        ("scale_max", 0),
        ("scorer", "magic"),
    ],
)
def test_invalid_criterion_rejected(sample_rubric_dict, field, value):
    bad = dict(sample_rubric_dict["criteria"][0], **{field: value})
    with pytest.raises(ValidationError):
        Criterion.from_dict(bad)


def test_unknown_criterion_lookup_rejected(sample_rubric_dict):
    rubric = Rubric.from_dict(sample_rubric_dict)
    with pytest.raises(ValidationError, match="no criterion"):
        rubric.criterion("not-there")


def test_empty_rubric_file_rejected(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValidationError, match="empty"):
        load_rubric(str(path))


def test_content_hash_is_plain_sha256():
    assert content_hash({"b": 1, "a": 2}) == content_hash({"a": 2, "b": 1})
