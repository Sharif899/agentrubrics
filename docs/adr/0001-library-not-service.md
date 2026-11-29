# ADR 0001: A library with a CLI, not a web service

## Status

Accepted.

## Context

Sherif already has a service that does evaluation: productionevalplatform
is a multitenant FastAPI platform with workspaces, roles, async runs, and
a web API. agentrubrics has a different job. It is meant to be used
inside other people's code: in a training script that checks a checkpoint,
in a notebook that compares two prompts, in CI that blocks a merge when a
model regresses, and from the shell when a human wants a quick answer.

A service would force every one of those uses through HTTP, auth, and a
running server. A library does not. It also keeps the maintenance surface
small: no tenancy, no auth, no database, no background workers. The
evaluation logic is the same either way, and the library is the part
other tools can reuse. If someone wants the service shape later, they can
put this library behind an API the way productionevalplatform puts its
own runner behind FastAPI.

## Decision

agentrubrics is a plain Python package with a small argparse CLI on top.
All behaviour lives in importable modules; the CLI is a thin wrapper that
loads files, calls the same functions, and prints results.

## Consequences

- The library works in scripts, notebooks, and CI with no server.
- There is no auth or tenancy to maintain, and no database to migrate.
- Anything the CLI can do, a Python caller can do with more control.
- Serving results over HTTP is out of scope and would be a separate
  project built on top of this one.
