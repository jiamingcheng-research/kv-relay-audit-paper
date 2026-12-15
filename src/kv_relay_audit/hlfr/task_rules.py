"""What differs between the bolt-on experiment's tasks: the answer instruction, the critic's
hint, the answer parser, and how a dataset record becomes an example.

A GSM8K gold answer is the reference solution's answer parsed like the editor's
(``scoring.parse_number_answer``), so thousands separators survive; ARC's is the
natural task's gold label.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from kv_relay_audit.contracts.hlfr import HLFRTaskName
from kv_relay_audit.hlfr.scoring import AnswerParser, parse_number_answer
from kv_relay_audit.tasks.answers import parse_boxed_choice
from kv_relay_audit.tasks.readers import GSM8KRecord, arc_item


@dataclass(frozen=True)
class HLFRItem:
    example_id: str
    question: str
    gold: str


def _gsm8k_item(record: Mapping[str, Any], example_id: str) -> HLFRItem:
    parsed = GSM8KRecord.model_validate(record)
    gold = parse_number_answer(parsed.answer)
    if not gold:
        raise ValueError(f"{example_id} has no parseable gold answer")
    return HLFRItem(example_id=example_id, question=parsed.question.strip(), gold=gold)


def _arc_item(record: Mapping[str, Any], example_id: str) -> HLFRItem:
    natural = arc_item(record, example_id)
    return HLFRItem(example_id=example_id, question=natural.question, gold=natural.gold)


@dataclass(frozen=True)
class HLFRTaskRules:
    answer_instruction: str
    """Closes the draft and the editor prompts."""
    critic_hint: str
    parse_answer: AnswerParser
    read_item: Callable[[Mapping[str, Any], str], HLFRItem]
    """The example a dataset record holds, given its example ID."""


TASK_RULES: dict[HLFRTaskName, HLFRTaskRules] = {
    "gsm8k": HLFRTaskRules(
        answer_instruction=(
            "Reason step by step and put the final answer inside \\boxed{YOUR_FINAL_ANSWER}."
        ),
        critic_hint=(
            "Check every arithmetic step, hidden assumption, and whether the boxed answer follows."
        ),
        parse_answer=parse_number_answer,
        read_item=_gsm8k_item,
    ),
    "arc_challenge": HLFRTaskRules(
        answer_instruction=(
            "Reason step by step. Select A, B, C, or D and put only the selected letter "
            "inside \\boxed{YOUR_FINAL_ANSWER}."
        ),
        critic_hint=(
            "Check every option against the question and identify a concrete "
            "counterexample or conflict."
        ),
        parse_answer=parse_boxed_choice,
        read_item=_arc_item,
    ),
}
