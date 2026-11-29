"""Public API for agentrubrics."""

from .adversarial import (
    ADVERSARIAL_CATEGORIES,
    adversarial_dataset,
    adversarial_tasks,
    is_adversarial,
    list_categories,
)
from .agents import Agent, AgentResult, LocalMathAgent, OpenAICompatibleAgent
from .compare import Leaderboard, LeaderboardRow, compare_runs
from .datasets import EvalDataset, EvalTask, load_dataset, load_hf_dataset
from .errors import (
    AgentRubricsError,
    ConfigurationError,
    NotFoundError,
    ProviderError,
    RateLimitError,
    ValidationError,
)
from .judge import JudgeScore, LLMJudge
from .providers import ChatClient, ChatResponse, ProviderConfig, config_from_env
from .review import BlindItem, BlindReviewQueue, Review
from .rubrics import Criterion, Rubric, dump_rubric_yaml, load_rubric
from .runner import RunResult, TaskResult, run_eval
from .scorers import SCORERS, get_scorer, score_with

__version__ = "0.1.0"

__all__ = [
    "ADVERSARIAL_CATEGORIES",
    "SCORERS",
    "Agent",
    "AgentResult",
    "AgentRubricsError",
    "BlindItem",
    "BlindReviewQueue",
    "ChatClient",
    "ChatResponse",
    "ConfigurationError",
    "Criterion",
    "EvalDataset",
    "EvalTask",
    "JudgeScore",
    "LLMJudge",
    "Leaderboard",
    "LeaderboardRow",
    "LocalMathAgent",
    "NotFoundError",
    "OpenAICompatibleAgent",
    "ProviderConfig",
    "ProviderError",
    "RateLimitError",
    "Review",
    "Rubric",
    "RunResult",
    "TaskResult",
    "ValidationError",
    "adversarial_dataset",
    "adversarial_tasks",
    "compare_runs",
    "config_from_env",
    "dump_rubric_yaml",
    "get_scorer",
    "is_adversarial",
    "list_categories",
    "load_dataset",
    "load_hf_dataset",
    "load_rubric",
    "run_eval",
    "score_with",
]
