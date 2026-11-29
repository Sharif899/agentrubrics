"""LLM-as-judge scoring against rubric criteria.

The judge asks a real chat model to score one agent answer against one
rubric criterion and to return a JSON object with a score and a short
rationale. The score is validated to be an integer inside the criterion
scale; unparseable or out-of-range replies are retried, then reported as
a provider error. The judge never invents a score: when the model will
not answer in the required shape, the grade fails loudly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .datasets import EvalTask
from .errors import ProviderError
from .providers import ChatClient
from .rubrics import Criterion

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class JudgeScore:
    """One criterion graded by the judge."""

    criterion_id: str
    score: int
    rationale: str
    raw: str = ""


class LLMJudge:
    """Grades answers against rubric criteria with a chat model."""

    def __init__(
        self,
        client: ChatClient,
        temperature: float = 0.0,
        max_tokens: int = 512,
        max_retries: int = 2,
    ) -> None:
        self.client = client
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    def build_messages(
        self,
        task: EvalTask,
        answer: str,
        criterion: Criterion,
    ) -> list[dict]:
        reference = f"\nReference answer: {task.reference}" if task.reference else ""
        return [
            {
                "role": "system",
                "content": (
                    "You are a strict evaluator. Score the answer against "
                    "the criterion on a scale from 0 to "
                    f"{criterion.scale_max}, where 0 means the criterion is "
                    "not met at all and "
                    f"{criterion.scale_max} means it is fully met. Reply "
                    'with JSON only: {"score": <integer>, "rationale": '
                    '"<one sentence>"}. No other text.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Criterion: {criterion.name}\n"
                    f"{criterion.description}\n\n"
                    f"Task: {task.prompt}{reference}\n\n"
                    f"Agent answer: {answer}"
                ),
            },
        ]

    def _parse(self, text: str, criterion: Criterion) -> JudgeScore:
        match = _JSON_RE.search(text)
        if match is None:
            raise ProviderError(
                f"Judge reply contained no JSON object: {text[:200]!r}"
            )
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"Judge reply was not valid JSON: {text[:200]!r}"
            ) from exc
        score = data.get("score")
        rationale = data.get("rationale", "")
        if not isinstance(score, int) or isinstance(score, bool):
            raise ProviderError(
                f"Judge score must be an integer, got {score!r}."
            )
        if not 0 <= score <= criterion.scale_max:
            raise ProviderError(
                f"Judge score {score} is outside the 0 to "
                f"{criterion.scale_max} scale."
            )
        if not isinstance(rationale, str):
            raise ProviderError("Judge rationale must be a string.")
        return JudgeScore(
            criterion_id=criterion.id,
            score=score,
            rationale=rationale,
            raw=text,
        )

    def grade(
        self,
        task: EvalTask,
        answer: str,
        criterion: Criterion,
    ) -> JudgeScore:
        """Grade one answer against one criterion, retrying bad replies."""
        messages = self.build_messages(task, answer, criterion)
        last_error: ProviderError | None = None
        for _ in range(self.max_retries + 1):
            response = self.client.complete(
                messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            try:
                return self._parse(response.text, criterion)
            except ProviderError as exc:
                last_error = exc
        raise last_error or ProviderError("Judge grading failed.")
