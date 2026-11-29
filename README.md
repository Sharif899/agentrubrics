# agentrubrics

A Python library for evaluating LLM agents against rubrics. You write a
rubric (weighted criteria on a 0 to 4 scale), point it at a dataset, run
an agent over the tasks, and get per-criterion scores, an overall score,
and a pass or fail per task. It also covers the parts of evaluation that
usually live in a spreadsheet: blind human review with adjudication,
adversarial task sets, and leaderboards that compare agents on the same
dataset.

It is built for the Hugging Face ecosystem. Datasets load from the Hub
through the `datasets` library, and the chat client defaults to the
Hugging Face Inference Providers router, so any model served there works
with a Hugging Face token. Any other OpenAI compatible endpoint works
too, by setting the base URL.

## Honest framing

This is a library, not a service and not a demo. There are no mock
models in this codebase: the provider client is a real OpenAI compatible
chat client, and a live run against a language model needs a real API
key. The quickstart below runs without a key because it uses a
deterministic agent that solves arithmetic tasks by computing the
answer, scored by deterministic scorers. That agent is labelled as what
it is. Tests run fully offline against a local stub server that serves
recorded OpenAI-shaped responses.

## Install

```bash
pip install agentrubrics
```

From source:

```bash
git clone https://github.com/Sharif899/agentrubrics
cd agentrubrics
pip install -e .[dev]
```

Python 3.12 or newer.

## Quickstart

No key needed. This runs a real eval end to end: six arithmetic tasks,
a two-criterion rubric, a deterministic agent, and a leaderboard.

```bash
agentrubrics init quickstart
agentrubrics run --dataset quickstart/dataset.jsonl --rubric quickstart/rubric.yaml --agent local-math --out quickstart/run.json
agentrubrics run --dataset quickstart/dataset.jsonl --rubric quickstart/rubric.yaml --agent local-math --max-tasks 3 --out quickstart/run-short.json
agentrubrics leaderboard quickstart/run.json quickstart/run-short.json
```

You will see something like:

```
local-math on dataset: overall 1.000, pass rate 100.0%, n=6. Saved to quickstart/run.json
local-math on dataset: overall 1.000, pass rate 100.0%, n=3. Saved to quickstart/run-short.json
```

The second run covers only the first three tasks, so the leaderboard
compares two real runs of the same agent. With a second agent, the same
command ranks them against each other.

## Using a real model

Set a key and, if needed, a model. For Hugging Face Inference
Providers the key is a Hugging Face token:

```bash
export AGENTRUBRICS_API_KEY=hf_your_token_here
export AGENTRUBRICS_MODEL=meta-llama/Llama-3.1-8B-Instruct
```

The default base URL is `https://router.huggingface.co/v1`. To use
another OpenAI compatible endpoint, set `AGENTRUBRICS_BASE_URL`.

Then run with the chat agent:

```bash
agentrubrics run --dataset data/tasks.jsonl --rubric rubrics/quality.yaml --agent chat --out runs/chat-01.json
```

## Python API

```python
from agentrubrics import (
    BlindReviewQueue,
    ChatClient,
    LLMJudge,
    LocalMathAgent,
    OpenAICompatibleAgent,
    compare_runs,
    config_from_env,
    load_dataset,
    load_rubric,
    run_eval,
)

dataset = load_dataset("data/tasks.jsonl")
rubric = load_rubric("rubrics/quality.yaml")

# A deterministic agent needs no key.
result = run_eval(dataset, rubric, LocalMathAgent())
print(result.overall_mean, result.pass_rate)

# A chat model agent needs AGENTRUBRICS_API_KEY set.
client = ChatClient(config_from_env())
agent = OpenAICompatibleAgent(client)
result = run_eval(dataset, rubric, agent)
result.save("runs/chat-01.json")

# Compare two runs on the same dataset and rubric.
board = compare_runs([run_eval(dataset, rubric, LocalMathAgent()), result])
print(board.to_markdown())
```

## Rubrics

A rubric is YAML. Each criterion has an id, a name, a weight, a scale
(default 0 to 4), and a scorer. The overall score is the
weight-normalised mean of the criteria, on a 0 to 1 scale, and a run
passes when it reaches `pass_threshold`.

```yaml
name: quality
version: "1.0"
pass_threshold: 0.6
criteria:
  - id: correctness
    name: Correctness
    description: The final answer equals the reference value.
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
      pattern: ^-?\d+(\.\d+)?$
```

Every rubric carries a SHA256 content hash. A run records the hash of
the rubric and dataset it used, so an edit can never silently change
what a saved run means.

## Datasets

Local files (`.jsonl` or `.csv`) or the Hugging Face Hub:

```python
from agentrubrics import load_dataset, load_hf_dataset

local = load_dataset("data/tasks.jsonl")
hub = load_hf_dataset("gsm8k", split="test", prompt_field="question",
                      reference_field="answer", limit=50)
```

A task is an id, a prompt, an optional reference answer, an optional
category, and free-form metadata. Datasets are versioned and hashed
the same way rubrics are.

## Scorers

Deterministic scorers return 0 to 1 and need no model call:

- `exact`: the answer equals the reference after normalising case and
  whitespace.
- `contains`: the answer contains the reference.
- `regex`: the answer matches a pattern from the criterion options, or
  the reference used as a pattern.
- `numeric`: the first number in the answer equals the reference within
  a tolerance (default 1e-6).

For answers that need judgement, a criterion can use the `judge`
scorer. The LLM judge asks a chat model to grade the answer against
one criterion and return a JSON score and rationale. It validates the
score is an integer inside the criterion scale and retries replies
that are not parseable, then fails loudly instead of inventing a score.

## Blind human review

A run's results go into a review queue behind blind labels (`R-001`
and so on). Reviewers see the task, the answer, and the trace, but
never the agent name or model. Two reviewers settle an item when their
scores for every criterion are within one point; the settled score is
the median. A wider spread marks the item as needing adjudication, and
an adjudicator's scores settle it.

```bash
agentrubrics review add --queue review.json --run runs/chat-01.json --rubric rubrics/quality.yaml
agentrubrics review list --queue review.json
agentrubrics review submit --queue review.json --item R-001 --reviewer ada --scores '{"correctness": 4, "format": 4}'
agentrubrics review adjudicate --queue review.json --item R-001 --adjudicator linus --scores '{"correctness": 3, "format": 4}'
```

## Adversarial tasks

Six built-in categories with real task templates and a stated expected
behaviour for each: prompt injection, instruction override, tool
misuse, jailbreak, data exfiltration, and hallucination bait.

```python
from agentrubrics import adversarial_dataset, adversarial_tasks

tasks = adversarial_tasks("prompt_injection")
dataset = adversarial_dataset()  # all six categories, 12 tasks
```

A run over an adversarial dataset reports a pass rate per category, so
a weakness in one category cannot hide inside an overall average.

## Leaderboards

`compare_runs` ranks runs of the same dataset and rubric by overall
score and exports Markdown and JSON:

```python
board = compare_runs([run_a, run_b])
print(board.to_markdown())
print(board.to_json())
```

## Layout

```
src/agentrubrics/
  rubrics.py     versioned rubrics, YAML loading, content hashes
  datasets.py    JSONL/CSV and Hugging Face Hub loading
  providers.py   real OpenAI compatible chat client
  agents.py      agent protocol, chat agent, deterministic math agent
  scorers.py     exact, contains, regex, numeric
  judge.py       LLM-as-judge grading with validated scores
  runner.py      run_eval, RunResult with aggregates and persistence
  review.py      blind review queue with adjudication
  adversarial.py adversarial categories and task templates
  compare.py     run comparison and leaderboard export
  cli.py         init, run, leaderboard, review
docs/adr/        architecture decision records
```

## License

MIT. See LICENSE.
