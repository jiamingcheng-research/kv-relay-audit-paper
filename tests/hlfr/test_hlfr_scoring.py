"""The bolt-on experiment's specs, prompts, answers and decisions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, get_args

import pytest
import tomli
from pydantic import ValidationError

from kv_relay_audit.contracts.hlfr import (
    HLFRExperimentSpec,
    HLFRTask,
    HLFRTaskName,
    load_hlfr_experiment,
)
from kv_relay_audit.hlfr.items import hlfr_items
from kv_relay_audit.hlfr.prompts import critic_messages, draft_messages, editor_messages
from kv_relay_audit.hlfr.scoring import EditScore, parse_decision, parse_number_answer, score_edit
from kv_relay_audit.hlfr.task_rules import TASK_RULES
from tests.oracles import paper_run_hlfr_prompts as paper
from tests.support.paths import FIXTURES, HLFR_EXPERIMENTS

EDITOR_OUTPUTS = [
    json.loads(line) for line in (FIXTURES / "hlfr-outputs.jsonl").read_text().splitlines()
]


@pytest.mark.parametrize(
    "path", sorted(HLFR_EXPERIMENTS.glob("*.toml")), ids=lambda path: path.stem
)
def test_the_bolt_on_experiments_hold_training_examples_1000_to_1099(path: Path) -> None:
    experiment = load_hlfr_experiment(path)
    assert experiment.name == path.stem
    assert (experiment.task.first, experiment.task.examples, experiment.batch_size) == (
        1000,
        100,
        5,
    )
    assert (
        experiment.editor.chat_template_kwargs
        == experiment.critic.chat_template_kwargs
        == {"enable_thinking": False}
    )


def test_batches_must_fill_the_examples() -> None:
    with (HLFR_EXPERIMENTS / "hlfr-gsm8k.toml").open("rb") as handle:
        spec = tomli.load(handle)
    spec["task"]["examples"] = 99
    with pytest.raises(ValidationError, match="99 examples do not fill batches of 5"):
        HLFRExperimentSpec.model_validate(spec)


@pytest.mark.parametrize("task", get_args(HLFRTaskName))
def test_the_prompts_are_the_papers(task: HLFRTaskName) -> None:
    question, draft, critique = "Q?\na: x", "I think \\boxed{4}.", "Step 2 is wrong."
    system = paper.SYSTEM

    assert draft_messages(
        system_message=system, task=task, question=question
    ) == paper.draft_messages(question=question, task=task)
    assert critic_messages(
        system_message=system, task=task, question=question, draft=draft
    ) == paper.critic_messages(question=question, draft=draft, task=task)
    for visible, slots in ((None, 0), (critique, 0), (None, 16)):
        assert editor_messages(
            system_message=system,
            task=task,
            question=question,
            draft=draft,
            visible_critique=visible,
            latent_slots=slots,
        ) == paper.editor_messages(
            question=question,
            draft=draft,
            task=task,
            visible_critique=visible,
            latent_slots=slots,
        )


@pytest.mark.parametrize(
    "fixture", EDITOR_OUTPUTS, ids=lambda fixture: f"{fixture['case']}-{fixture['example_id']}"
)
def test_editor_outputs_score_as_the_paper_runner_scores_them(fixture: dict[str, Any]) -> None:
    """The answer is the one the paper's runner parses; the decision is found wherever
    it stands, and agrees with a line parse where it stands alone on a line."""
    text = fixture["raw_output"]
    assert (
        TASK_RULES[fixture["task"]].parse_answer(text)
        == fixture["checked_prediction"]
        == paper.parse_prediction(text)
    )
    decision = parse_decision(text)
    if fixture["case"] == "none":
        assert decision is None
    else:
        assert decision in {"KEEP", "REPLACE"}
    if fixture["line_decision"] is not None:
        assert decision == fixture["line_decision"]


@pytest.mark.parametrize(
    ("text", "decision"),
    [
        ("DECISION: REPLACE\n\\boxed{4}", "REPLACE"),
        ("### **Decision: keep**", "KEEP"),
        ("Checked. DECISION: REPLACE, then DECISION: KEEP", "REPLACE"),
        ("DECISION: maybe", None),
    ],
)
def test_the_decision_is_the_first_one_in_the_output(text: str, decision: str | None) -> None:
    assert parse_decision(text) == decision


@pytest.mark.parametrize(
    ("text", "score"),
    [
        ("DECISION: KEEP", EditScore("KEEP", "7", "5", True)),
        ("DECISION: REPLACE", EditScore("REPLACE", "7", "7", False)),
        ("no decision", EditScore(None, "7", None, False)),
    ],
)
def test_a_decision_picks_the_draft_or_the_checked_answer(text: str, score: EditScore) -> None:
    assert (
        score_edit(
            text + r" \boxed{7}",
            parse=TASK_RULES["gsm8k"].parse_answer,
            draft_prediction="5",
            gold="5",
        )
        == score
    )


def test_the_items_are_the_window_from_the_first_position() -> None:
    task = HLFRTask.model_validate(
        {
            "name": "gsm8k",
            "split": "train",
            "dataset": {"file": "gsm8k.jsonl"},
            "first": 2,
            "examples": 3,
        }
    )
    records = [
        {"question": f"Crate {n}?", "answer": f"{n} crates.\n#### {1000 * n:,}"} for n in range(6)
    ]

    items = hlfr_items(task, records)

    assert [item.example_id for item in items] == [
        "gsm8k-train-2",
        "gsm8k-train-3",
        "gsm8k-train-4",
    ]
    assert [item.gold for item in items] == ["2000", "3000", "4000"]
    with pytest.raises(ValueError, match=re.escape("needs records 2..4, the split has 4")):
        hlfr_items(task, records[:4])


def test_arc_label_takes_precedence_over_numbers_only_for_choice_tasks() -> None:
    text = r"DECISION: REPLACE \boxed{\text{B: 12}}"
    assert TASK_RULES["arc_challenge"].parse_answer(text) == "b"
    assert parse_number_answer(text) == paper.parse_prediction(text) == "12"
