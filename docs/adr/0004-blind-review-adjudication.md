# ADR 0004: Blind review with two reviewers and adjudication on disagreement

## Status

Accepted.

## Context

A human review that shows the model name next to the answer is not a
fair review. Reviewers who know they are looking at a strong model
grade it generously, and reviewers who know they are looking at a weak
one grade it harshly. The review queue exists to catch what automatic
scoring misses, so it has to remove that bias or it is worse than
useless: it would rubber-stamp the reputation of the model instead of
checking the answer.

One reviewer is not enough either. A single reviewer can misread a task
or apply a criterion loosely, and there is nothing to catch it. Two
reviewers who agree give a usable score. Two reviewers who disagree by a
lot are telling you something: either the criterion is unclear or the
answer is genuinely borderline, and averaging their scores would hide
exactly that signal.

The threshold matters. On a 0 to 4 scale, a one-point gap is a normal
difference of opinion between two careful reviewers. Anything larger is
a full grade step or more, and it means the reviewers did not see the
same answer.

## Decision

Review items carry blind labels (R-001 and so on). Reviewers see the
task, the answer, the trace, and each criterion's scale, but never the
agent name or model. Two reviews settle an item when no criterion's
scores spread by more than 1.0; the settled score is the per-criterion
median. A wider spread marks the item as needing adjudication, and an
adjudicator's scores settle it. Reviews are append only.

## Consequences

- Model identity cannot bias a review, because reviewers never see it.
- A one-point disagreement is treated as noise; a larger one is treated
  as a signal and routed to a human.
- The median resists a single outlier review, so one careless score
  cannot move a settled item much.
- Adjudication is explicit and recorded, so a disputed item leaves a
  trail instead of a quiet average.
- Items with a single review stay open. Nothing is treated as settled
  on one person's say-so.
