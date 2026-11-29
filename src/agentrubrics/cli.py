"""Command line interface for agentrubrics.

Subcommands:

- ``init <dir>``: write the quickstart rubric and dataset.
- ``run``: run an agent over a dataset with a rubric and save the run.
- ``leaderboard``: compare saved runs and print a Markdown leaderboard.
- ``review``: blind human review of a saved run (add, list, submit,
  adjudicate).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agents import LocalMathAgent, OpenAICompatibleAgent
from .compare import compare_runs
from .datasets import load_dataset
from .errors import AgentRubricsError, ValidationError
from .judge import LLMJudge
from .providers import ChatClient, config_from_env
from .review import BlindReviewQueue
from .rubrics import load_rubric
from .runner import RunResult, run_eval

EXAMPLE_RUBRIC_YAML = """\
name: quickstart-math
version: "1.0"
description: Small arithmetic rubric for the quickstart.
pass_threshold: 0.6
criteria:
  - id: correctness
    name: Correctness
    description: The final numeric answer equals the reference value.
    weight: 1.0
    scale_max: 4
    scorer: numeric
  - id: format
    name: Answer format
    description: The answer is a single number with no extra text.
    weight: 0.5
    scale_max: 4
    scorer: regex
    scorer_options:
      pattern: ^-?\\d+(\\.\\d+)?$
"""

EXAMPLE_DATASET_JSONL = """\
{"id": "math-1", "prompt": "What is 17 + 25?", "reference": "42"}
{"id": "math-2", "prompt": "Compute 8 * 6.", "reference": "48"}
{"id": "math-3", "prompt": "What is 100 - 37?", "reference": "63"}
{"id": "math-4", "prompt": "What is 10 / 4?", "reference": "2.5"}
{"id": "math-5", "prompt": "What is 7 * 9 + 3?", "reference": "66"}
{"id": "math-6", "prompt": "What is 144 / 12?", "reference": "12"}
"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentrubrics",
        description="Rubric-based evaluation for LLM agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Write the quickstart rubric and dataset.")
    init.add_argument("directory", help="Directory to write the files into.")

    run = sub.add_parser("run", help="Run an agent over a dataset.")
    run.add_argument("--dataset", required=True, help="Dataset file (.jsonl or .csv).")
    run.add_argument("--rubric", required=True, help="Rubric file (.yaml).")
    run.add_argument(
        "--agent",
        choices=["local-math", "chat"],
        default="local-math",
        help="Agent to run: local-math (deterministic, no key) or chat "
        "(OpenAI compatible model, needs AGENTRUBRICS_API_KEY).",
    )
    run.add_argument("--out", required=True, help="Where to save the run JSON.")
    run.add_argument("--max-tasks", type=int, default=None)

    board = sub.add_parser("leaderboard", help="Compare saved runs.")
    board.add_argument("runs", nargs="+", help="Run JSON files to compare.")
    board.add_argument("--json-out", default=None, help="Also save JSON here.")

    review = sub.add_parser("review", help="Blind human review.")
    review_sub = review.add_subparsers(dest="review_command", required=True)
    review_add = review_sub.add_parser("add", help="Add a run to a queue.")
    review_add.add_argument("--queue", required=True)
    review_add.add_argument("--run", required=True)
    review_add.add_argument(
        "--rubric",
        default=None,
        help="Rubric file, so review scores are validated against each "
        "criterion's own scale. Without it every criterion scores 0 to 4.",
    )
    review_list = review_sub.add_parser("list", help="List blind items.")
    review_list.add_argument("--queue", required=True)
    review_submit = review_sub.add_parser("submit", help="Submit a review.")
    review_submit.add_argument("--queue", required=True)
    review_submit.add_argument("--item", required=True)
    review_submit.add_argument("--reviewer", required=True)
    review_submit.add_argument(
        "--scores", required=True, help='JSON object, e.g. \'{"correctness": 4}\'.'
    )
    review_submit.add_argument("--notes", default="")
    review_adj = review_sub.add_parser("adjudicate", help="Settle a disputed item.")
    review_adj.add_argument("--queue", required=True)
    review_adj.add_argument("--item", required=True)
    review_adj.add_argument("--adjudicator", required=True)
    review_adj.add_argument("--scores", required=True, help="JSON object of scores.")
    return parser


def _cmd_init(args: argparse.Namespace) -> int:
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)
    rubric_path = directory / "rubric.yaml"
    dataset_path = directory / "dataset.jsonl"
    rubric_path.write_text(EXAMPLE_RUBRIC_YAML, encoding="utf-8")
    dataset_path.write_text(EXAMPLE_DATASET_JSONL, encoding="utf-8")
    print(f"Wrote {rubric_path}")
    print(f"Wrote {dataset_path}")
    return 0


def _build_agent(name: str):
    if name == "local-math":
        return LocalMathAgent()
    if name == "chat":
        return OpenAICompatibleAgent(ChatClient(config_from_env()))
    raise ValidationError(f"Unknown agent {name!r}.")


def _cmd_run(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    rubric = load_rubric(args.rubric)
    agent = _build_agent(args.agent)
    judge = None
    if any(c.scorer == "judge" for c in rubric.criteria):
        judge = LLMJudge(ChatClient(config_from_env()))
    result = run_eval(dataset, rubric, agent, judge=judge, max_tasks=args.max_tasks)
    result.save(args.out)
    print(
        f"{result.agent_name} on {result.dataset_name}: "
        f"overall {result.overall_mean:.3f}, pass rate {result.pass_rate:.1%}, "
        f"n={result.n}. Saved to {args.out}"
    )
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    runs = [RunResult.load(path) for path in args.runs]
    board = compare_runs(runs)
    print(board.to_markdown())
    if args.json_out:
        Path(args.json_out).write_text(board.to_json(), encoding="utf-8")
        print(f"Saved JSON to {args.json_out}")
    return 0


def _load_queue(path: str) -> BlindReviewQueue:
    if Path(path).exists():
        return BlindReviewQueue.load(path)
    return BlindReviewQueue()


def _parse_scores(text: str) -> dict:
    try:
        scores = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Scores are not valid JSON: {exc}") from exc
    if not isinstance(scores, dict):
        raise ValidationError("Scores must be a JSON object of criterion scores.")
    return scores


def _cmd_review(args: argparse.Namespace) -> int:
    queue = _load_queue(args.queue)
    if args.review_command == "add":
        run = RunResult.load(args.run)
        scales = None
        if args.rubric:
            rubric = load_rubric(args.rubric)
            scales = {c.id: c.scale_max for c in rubric.criteria}
        ids = queue.add_run(run, scales=scales)
        queue.save(args.queue)
        print(f"Added {len(ids)} items to {args.queue}: {', '.join(ids)}")
    elif args.review_command == "list":
        for item in queue.open_items():
            scales = ", ".join(
                f"{c}=0-{item.scales[c]}" for c in item.criterion_ids
            )
            print(
                f"{item.item_id} task={item.task_id} status={item.status} "
                f"reviews={item.review_count} scales={scales}"
            )
    elif args.review_command == "submit":
        scores = _parse_scores(args.scores)
        status = queue.submit(args.item, args.reviewer, scores, notes=args.notes)
        queue.save(args.queue)
        print(f"Review submitted for {args.item}. Status: {status}")
    elif args.review_command == "adjudicate":
        scores = _parse_scores(args.scores)
        status = queue.adjudicate(args.item, args.adjudicator, scores)
        queue.save(args.queue)
        print(f"Item {args.item} adjudicated. Status: {status}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            return _cmd_init(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "leaderboard":
            return _cmd_leaderboard(args)
        if args.command == "review":
            return _cmd_review(args)
    except AgentRubricsError as exc:
        print(f"agentrubrics: error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"agentrubrics: error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
