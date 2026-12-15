from __future__ import annotations

import pytest

from kv_relay_audit.contracts.hlfr import HLFRTask
from kv_relay_audit.hlfr.items import hlfr_items
from kv_relay_audit.hlfr.scoring import EditScore, score_edit
from kv_relay_audit.hlfr.task_rules import TASK_RULES


def test_an_example_needs_a_gold_answer() -> None:
    task = HLFRTask.model_validate(
        {
            "name": "gsm8k",
            "split": "train",
            "dataset": {"file": "gsm8k.jsonl"},
            "first": 0,
            "examples": 1,
        }
    )
    with pytest.raises(ValueError, match="gsm8k-train-0 has no parseable gold answer"):
        hlfr_items(task, [{"question": "Crates?", "answer": "No number here."}])


def test_an_empty_answer_never_matches_an_empty_gold() -> None:
    assert score_edit(
        r"DECISION: REPLACE \boxed{}",
        parse=TASK_RULES["gsm8k"].parse_answer,
        draft_prediction="",
        gold="",
    ) == EditScore("REPLACE", "", "", False)
