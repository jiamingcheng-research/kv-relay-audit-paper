"""The answer parsers on literal strings: boxed numbers, boxed ARC labels and FINAL fields."""

from __future__ import annotations

import pytest

from kv_relay_audit.tasks.answers import (
    extract_boxed_choice,
    extract_boxed_number,
    parse_final_label,
)
from kv_relay_audit.tasks.benchmarks import ARC_CHALLENGE, GSM8K


@pytest.mark.parametrize(
    ("text", "prediction"),
    [
        ("so \\boxed{1,080} dollars", "1080"),
        ("\\boxed{\\$1,150,000.50}", "1150000.50"),
        ("\\boxed{3,4567}", "3"),
        ("between 1, 2 and 3", "3"),
        ("about 12,000 people", "12000"),
    ],
)
def test_numbers_read_their_thousands_separators_whole(text: str, prediction: str) -> None:
    score = GSM8K.score(text, prediction, cap_hit=False, contract="qwen-thinking")
    assert (score.prediction, score.correct) == (prediction, True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"\boxed{B}", "b"),
        (r"\boxed{\text{B}}", "b"),
        (r"\boxed{\text{b: 123}}", "b"),
        (r"\boxed{A}\boxed{(B)}", "b"),
        (r"\boxed{B. 4 meters}", "b"),
        (r"\boxed{B: 20}", "b"),
        (r"\boxed{B}\boxed{answer: B}", None),
        (r"\boxed{Blue}", None),
        (r"\boxed{A cat}", None),
        (r"\boxed{B or C}", None),
        (r"\boxed{2: B}", None),
        ("B", None),
    ],
)
def test_arc_reads_only_a_leading_boxed_label(text: str, expected: str | None) -> None:
    score = ARC_CHALLENGE.score(text, "b", cap_hit=False, contract="qwen-thinking")
    assert (score.prediction, score.correct) == (expected, expected == "b")


@pytest.mark.parametrize(
    ("text", "number"),
    [
        (r"\boxed{a \boxed{7}", "7"),
        (r"\boxed{outer \boxed{inner} 7}", r"outer \boxed{inner"),
        (r"\boxed{4} then \boxed{5", "4"),
        (r"\boxed{", None),
        (r"\boxed{ none }", "none"),
        (r"\boxed{}", ""),
    ],
)
def test_the_last_closed_box_runs_to_the_first_closing_brace(text: str, number: str | None) -> None:
    assert extract_boxed_number(text) == number


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("\\boxed{( c )}", "c"),
        ("\\boxed{(C)x}", None),
        ("\\boxed{C.}", "C"),
        ("\\boxed{C.5}", None),
        ("\\boxed{C\u00a0: text}", "C"),
        ("\\boxed{C\u2003. text}", "C"),
        ("\\boxed{\uff23}", None),
        ("\\boxed{E}", None),
        ("\\boxed{}", None),
    ],
)
def test_arc_labels_take_unicode_whitespace_and_ascii_letters(text: str, label: str | None) -> None:
    assert extract_boxed_choice(text) == label


@pytest.mark.parametrize(
    ("text", "label", "reason"),
    [
        ("<think>B?</think>\nFINAL: C", "C", None),
        ("<think>FINAL: B</think>\nFINAL: C", "C", None),
        ("<think>still thinking", None, "truncated_thinking"),
        ("no field", None, "missing_final_field"),
        ("FINAL: A\nFINAL: B", None, "multiple_final_fields"),
        ("FINAL: A\ntrailing", None, "final_field_not_last"),
        ("FINAL: E", None, "invalid_or_multiple_label"),
    ],
)
def test_qwen_thinking_parse(text: str, label: str | None, reason: str | None) -> None:
    parse = parse_final_label(text, cap_hit=False, contract="qwen-thinking")
    assert (parse.label, parse.reason) == (label, reason)


def test_final_line_last_reads_the_whole_output_and_caps_fail() -> None:
    parse = parse_final_label("<think>open\nFINAL: C", cap_hit=False, contract="final-line-last")
    assert (parse.label, parse.reason) == ("C", None)
    parse = parse_final_label(
        "FINAL: B</think>\nFINAL: C", cap_hit=False, contract="final-line-last"
    )
    assert parse.reason == "multiple_final_fields"
    capped = parse_final_label("FINAL: C", cap_hit=True, contract="qwen-thinking")
    assert (capped.label, capped.reason) == (None, "generation_cap_hit")
