# ADR 0005: The quickstart runs without an API key and without a fake model

## Status

Accepted.

## Context

The README quickstart has to run end to end for a stranger with no
account and no key. That pulls against the library's own rule: there are
no mock models anywhere in the codebase. The usual way out is a fake
model that returns canned answers, but that would teach the reader
nothing and it would put exactly the thing the library forbids into the
shipped code.

The honest alternative is an agent that is simple but real. The
quickstart dataset is arithmetic, and arithmetic has a right answer that
a program can compute. A small agent that extracts the expression from
the prompt and evaluates it is a genuine agent for that task family: it
reads the task, does the work, and returns an answer and a trace. The
scorers that grade it are deterministic, so the whole run is exact and
reproducible. Nothing is canned and nothing pretends to be a language
model.

## Decision

The quickstart uses LocalMathAgent, a deterministic agent that solves
arithmetic tasks by evaluating the expression it finds in the prompt,
scored by the numeric and regex scorers. The LLM paths (the chat agent
and the LLM judge) are documented separately, need a real key, and are
tested against a local stub server that serves recorded OpenAI-shaped
responses, so the test suite still runs fully offline.

## Consequences

- `agentrubrics init` followed by `agentrubrics run` works on a fresh
  machine with no key and no network beyond installing the package.
- The quickstart proves the pipeline (dataset, agent, scorers,
  aggregation, leaderboard) with real components, not with a stub.
- The quickstart does not exercise the LLM judge. A reader who wants
  judge scoring has to set a key and follow the documented example.
- LocalMathAgent is labelled as what it is: a deterministic example
  agent for arithmetic, not a stand-in for a language model.
