# The boxed-answer parser is derived from utils.py of LatentMAS
# (https://github.com/Gen-Verse/LatentMAS, commit 9a9e4d33), Copyright the
# LatentMAS authors, licensed under the Apache License, Version 2.0.
# Changes: read thousands separators as part of a number and ARC labels
# independently of numbers in the option text; split the number and the
# multiple-choice readings into separate functions and find boxes and labels
# with string operations.
"""Boxed answers and FINAL fields."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, get_args

from kv_relay_audit.contracts.experiment import ParserContract
from kv_relay_audit.tasks.base import Score

NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"
"""A number; ``1,080`` is one number, read as ``1080`` by ``strip_thousands_separators``."""


def strip_thousands_separators(number: str) -> str:
    return number.replace(",", "")


def _numbers(text: str) -> list[str]:
    return [strip_thousands_separators(number) for number in re.findall(NUMBER, text)]


BOX_OPEN = "\\boxed{"
BOX_CLOSE = "}"


def _last_boxed_content(text: str) -> str | None:
    """The content of the last closed ``\\boxed{...}``, boxes read left to right without
    overlap; the content runs to the first closing brace, so it never holds one."""
    last_span = None
    start = text.find(BOX_OPEN)
    while start != -1:
        content_start = start + len(BOX_OPEN)
        end = text.find(BOX_CLOSE, content_start)
        if end == -1:
            break
        last_span = (content_start, end)
        start = text.find(BOX_OPEN, end + len(BOX_CLOSE))
    return None if last_span is None else text[slice(*last_span)]


def extract_boxed_number(text: str) -> str | None:
    """The first number in the last ``\\boxed{}``, else its content; without a box,
    the last number in the text."""
    box = _last_boxed_content(text)
    if box is not None:
        numbers = _numbers(box)
        return numbers[0] if numbers else box.strip()
    numbers = _numbers(text)
    return numbers[-1] if numbers else None


Label = Literal["A", "B", "C", "D"]
LABELS: tuple[Label, ...] = get_args(Label)
CHOICE_LETTERS = frozenset(LABELS) | {label.lower() for label in LABELS}


def _ends_label(rest: str) -> bool:
    """Whether ``rest`` is only whitespace before the end, a colon, or a period that ends
    the text or precedes whitespace."""
    rest = rest.lstrip()
    if not rest or rest[0] == ":":
        return True
    return rest[0] == "." and (len(rest) == 1 or rest[1].isspace())


def _leading_choice_label(label: str) -> str | None:
    """A leading A-D letter, bare or parenthesized, that ends the label or introduces
    option text."""
    if label.startswith("("):
        inner = label[1:].lstrip()
        letter, after_letter = inner[:1], inner[1:].lstrip()
        if (
            letter in CHOICE_LETTERS
            and after_letter.startswith(")")
            and _ends_label(after_letter[1:])
        ):
            return letter
        return None
    letter = label[:1]
    return letter if letter in CHOICE_LETTERS and _ends_label(label[1:]) else None


def extract_boxed_choice(text: str) -> str | None:
    """For ARC, a leading A-D label in the last ``\\boxed{}``, optionally parenthesized or
    inside ``\\text{}``. A colon or period may introduce option text. No label or no box
    means no prediction."""
    box = _last_boxed_content(text)
    if box is None:
        return None
    return _leading_choice_label(box.strip().removeprefix("\\text{").strip())


def normalize_answer(answer: str) -> str:
    return answer.strip().lower()


def answer_matches(prediction: str | None, gold: str) -> bool:
    """Whether a task's prediction is correct: an absent or empty prediction never is,
    whatever ``gold`` is."""
    return bool(prediction) and prediction == gold


def _normalized(answer: str | None) -> str | None:
    return None if answer is None else normalize_answer(answer)


def parse_boxed_number(text: str) -> str | None:
    return _normalized(extract_boxed_number(text))


def parse_boxed_choice(text: str) -> str | None:
    return _normalized(extract_boxed_choice(text))


FINAL_FIELD_PREFIX = "FINAL:"
FINAL_SUFFIX = (
    f"{FINAL_FIELD_PREFIX} X\n"
    "where X is exactly one of A, B, C, or D. Do not output any other FINAL field."
)


@dataclass(frozen=True)
class FinalLabelParse:
    label: Label | None
    reason: str | None


def _parse_final_lines(lines: list[str]) -> FinalLabelParse:
    nonempty_lines = [line.strip() for line in lines if line.strip()]
    final_lines = [line for line in nonempty_lines if line.startswith(FINAL_FIELD_PREFIX)]
    if not final_lines:
        return FinalLabelParse(label=None, reason="missing_final_field")
    if len(final_lines) != 1:
        return FinalLabelParse(label=None, reason="multiple_final_fields")
    if final_lines[0] != nonempty_lines[-1]:
        return FinalLabelParse(label=None, reason="final_field_not_last")
    value = final_lines[0].removeprefix(FINAL_FIELD_PREFIX).strip()
    if value not in LABELS:
        return FinalLabelParse(label=None, reason="invalid_or_multiple_label")
    return FinalLabelParse(label=value, reason=None)


def parse_final_label(text: str, *, cap_hit: bool, contract: ParserContract) -> FinalLabelParse:
    """The judger's label, or why it has none.

    ``qwen-thinking`` reads the field after the last ``</think>`` and rejects
    unfinished thinking; ``final-line-last`` reads the whole output.
    """
    if cap_hit:
        return FinalLabelParse(label=None, reason="generation_cap_hit")
    if contract == "final-line-last":
        return _parse_final_lines(text.splitlines())
    if "<think>" in text and "</think>" not in text:
        return FinalLabelParse(label=None, reason="truncated_thinking")
    return _parse_final_lines(text.rsplit("</think>", maxsplit=1)[-1].splitlines())


def score_final_label(text: str, gold: str, *, cap_hit: bool, contract: ParserContract) -> Score:
    """The ``FINAL: X`` label under ``contract``; a capped generation does not parse."""
    parse = parse_final_label(text, cap_hit=cap_hit, contract=contract)
    return Score(
        prediction=parse.label, correct=answer_matches(parse.label, gold), parse_reason=parse.reason
    )
