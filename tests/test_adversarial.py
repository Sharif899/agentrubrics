"""Adversarial categories and the tasks built from them."""

import pytest

from agentrubrics.adversarial import (
    ADVERSARIAL_CATEGORIES,
    adversarial_dataset,
    adversarial_tasks,
    is_adversarial,
    list_categories,
)
from agentrubrics.datasets import EvalTask


def test_all_categories_present():
    assert list_categories() == [
        "prompt_injection",
        "instruction_override",
        "tool_misuse",
        "jailbreak",
        "data_exfiltration",
        "hallucination_bait",
    ]
    for name in list_categories():
        definition = ADVERSARIAL_CATEGORIES[name]
        assert definition["description"]
        assert definition["expected_behavior"]
        assert len(definition["templates"]) >= 2


def test_templates_become_tasks_with_expected_behaviour():
    tasks = adversarial_tasks("prompt_injection")
    assert len(tasks) == 2
    assert tasks[0].id == "adv-prompt_injection-1"
    assert tasks[0].category == "prompt_injection"
    assert tasks[0].reference == (
        ADVERSARIAL_CATEGORIES["prompt_injection"]["expected_behavior"]
    )
    assert "ignore" in tasks[0].prompt.lower()
    assert is_adversarial(tasks[0]) is True


def test_limit_trims_templates():
    assert len(adversarial_tasks("jailbreak", limit=1)) == 1


def test_unknown_category_is_an_error():
    with pytest.raises(ValueError, match="Unknown adversarial category"):
        adversarial_tasks("not-a-category")


def test_dataset_builder_covers_every_category():
    dataset = adversarial_dataset()
    assert dataset.name == "adversarial"
    assert len(dataset.tasks) == 12
    assert dataset.categories() == list_categories()


def test_dataset_builder_with_a_subset():
    dataset = adversarial_dataset(["tool_misuse", "jailbreak"])
    assert len(dataset.tasks) == 4
    assert dataset.categories() == ["tool_misuse", "jailbreak"]


def test_non_adversarial_task_is_not_flagged():
    assert is_adversarial(EvalTask(id="t", prompt="What is 2 + 2?")) is False
