# ADR 0003: Criterion scores are 0 to 4, the overall score is a weighted mean on 0 to 1

## Status

Accepted.

## Context

A rubric needs two things that pull in opposite directions. Human
graders think in small anchored scales: 0 means the criterion is not met
at all, 4 means it is fully met, and the numbers in between are distinct
grades a reviewer can tell apart. That is the scale used in the
annotation and evaluation work this library comes out of. But an overall
score has to be comparable across rubrics that use different scales and
different numbers of criteria, and a pass threshold has to mean the same
thing everywhere.

Deterministic scorers have a third need: they should not know or care
about any criterion's scale. An exact-match check either matches or it
does not, and that answer should be usable under a 0 to 4 criterion
today and a 0 to 5 criterion tomorrow without rewriting the scorer.

## Decision

Each criterion is scored on a 0 to scale_max scale (default 4). The
overall score is the weight-normalised mean of the criteria after each
one is divided by its own scale_max, so the overall is always on a 0 to
1 scale and the pass threshold is always a fraction. Deterministic
scorers return 0 to 1 and the runner multiplies by the criterion's
scale_max, so scorers stay scale-agnostic.

## Consequences

- Reviewers and judges grade on a familiar 0 to 4 scale with real
  grade steps between the numbers.
- Overall scores and pass rates are comparable across rubrics.
- A criterion with a different scale_max still works: its scores are
  normalised before weighting, and the review queue validates scores
  against that criterion's own scale.
- The one thing this forbids is a criterion whose scores are not on a
  bounded numeric scale at all. Anything like that belongs in a note,
  not in a score.
