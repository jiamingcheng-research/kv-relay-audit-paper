"""Answers and decisions of the bolt-on experiment.

Answers parse as the natural tasks' boxed answers, with commas removed for
GSM8K. The editor's decision is the first ``DECISION: KEEP`` or
``DECISION: REPLACE`` anywhere in its output.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from kv_relay_audit.contracts.hlfr import Decision
from kv_relay_audit.tasks.answers import (
    answer_matches,
    parse_boxed_number,
    strip_thousands_separators,
)

AnswerParser = Callable[[str], str | None]


def parse_number_answer(text: str) -> str | None:
    """The boxed number with every comma removed first, as the paper's runner read it."""
    return parse_boxed_number(strip_thousands_separators(text))


DECISION_MARKERS: dict[Decision, str] = {"KEEP": "DECISION: KEEP", "REPLACE": "DECISION: REPLACE"}


def parse_decision(text: str) -> Decision | None:
    upper = text.upper()
    found = {
        decision: upper.find(marker)
        for decision, marker in DECISION_MARKERS.items()
        if marker in upper
    }
    return min(found, key=found.__getitem__) if found else None


@dataclass(frozen=True)
class EditScore:
    decision: Decision | None
    checked_prediction: str | None
    """The answer in the editor's own output, recorded even when it keeps the draft."""
    prediction: str | None
    """The draft's answer on KEEP, the checked answer on REPLACE, None without a decision."""
    correct: bool


def score_edit(
    text: str, *, parse: AnswerParser, draft_prediction: str | None, gold: str
) -> EditScore:
    """The editor's output ``text`` scored against ``gold``."""
    decision = parse_decision(text)
    checked = parse(text)
    prediction = {"KEEP": draft_prediction, "REPLACE": checked, None: None}[decision]
    return EditScore(
        decision=decision,
        checked_prediction=checked,
        prediction=prediction,
        correct=answer_matches(prediction, gold),
    )
