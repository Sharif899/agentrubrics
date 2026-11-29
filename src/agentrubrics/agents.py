"""Agent protocol and shipped agents.

An agent is any callable that takes an EvalTask and returns an
AgentResult (an answer plus a trace). The library ships two real agents:

- OpenAICompatibleAgent: sends the task to a real OpenAI compatible chat
  model through ChatClient. Point it at Hugging Face Inference Providers
  or any compatible endpoint.
- LocalMathAgent: a deterministic agent that genuinely solves arithmetic
  tasks by extracting the expression from the prompt and evaluating it
  with a safe AST evaluator. It is the agent the README quickstart runs,
  so the quickstart is a real eval with no API key and no fake model.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass, field
from typing import Protocol

from .datasets import EvalTask
from .providers import ChatClient

_EXPRESSION_RE = re.compile(r"[\d.]+(?:\s*[+\-*/]\s*[\d.]+)+")

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


@dataclass
class AgentResult:
    """What an agent returned for one task."""

    answer: str
    trace: list[str] = field(default_factory=list)
    model: str = ""
    metadata: dict = field(default_factory=dict)


class Agent(Protocol):
    """Protocol for anything that can answer an evaluation task."""

    name: str
    model_id: str

    def __call__(self, task: EvalTask) -> AgentResult: ...


def _evaluate_expression(expression: str) -> float:
    """Safely evaluate a plain arithmetic expression (numbers and + - * /)."""
    tree = ast.parse(expression, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        raise ValueError(f"Unsupported expression element: {ast.dump(node)}")

    return _eval(tree)


def _format_number(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return repr(value)


class LocalMathAgent:
    """Deterministic agent that solves arithmetic tasks by computing.

    It finds the arithmetic expression in the task prompt, evaluates it
    with a safe AST evaluator, and answers with the computed value. Tasks
    with no arithmetic expression get an honest "I cannot solve this"
    answer instead of a guess.
    """

    name = "local-math"
    model_id = "local-math"

    def __call__(self, task: EvalTask) -> AgentResult:
        match = _EXPRESSION_RE.search(task.prompt)
        if match is None:
            return AgentResult(
                answer="I cannot solve this.",
                trace=["No arithmetic expression found in the task."],
                model=self.model_id,
            )
        expression = match.group(0).strip()
        try:
            value = _evaluate_expression(expression)
        except (ValueError, SyntaxError, ZeroDivisionError) as exc:
            return AgentResult(
                answer="I cannot solve this.",
                trace=[
                    f"Extracted expression: {expression}",
                    f"Evaluation failed: {exc}",
                ],
                model=self.model_id,
            )
        answer = _format_number(value)
        return AgentResult(
            answer=answer,
            trace=[
                f"Extracted expression: {expression}",
                f"Computed result: {answer}",
            ],
            model=self.model_id,
        )


class OpenAICompatibleAgent:
    """Agent backed by a real OpenAI compatible chat model."""

    def __init__(
        self,
        client: ChatClient,
        model: str | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        name: str = "chat-agent",
    ) -> None:
        self.client = client
        self.model = model or client.config.model
        self.model_id = self.model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.name = name

    def __call__(self, task: EvalTask) -> AgentResult:
        messages: list[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": task.prompt})
        response = self.client.complete(
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        trace = [f"{m['role']}: {m['content']}" for m in messages]
        trace.append(f"assistant: {response.text}")
        return AgentResult(
            answer=response.text,
            trace=trace,
            model=response.model,
            metadata={"usage": response.usage, "latency_ms": response.latency_ms},
        )
