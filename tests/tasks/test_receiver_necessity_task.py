from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kv_relay_audit.contracts.arms import PAPER_ARMS
from kv_relay_audit.contracts.donors import cyclic_donors, donors_from_metadata
from kv_relay_audit.contracts.experiment import load_experiment
from kv_relay_audit.tasks.answers import parse_final_label
from kv_relay_audit.tasks.base import Role
from kv_relay_audit.tasks.receiver_necessity import ProseItem, ReceiverNecessityTask
from tests.support.experiments import dataset_items
from tests.support.judger_outputs import fixture_id, judger_outputs
from tests.support.paths import DATASET, EXPERIMENTS, PROSE_DATASET

TASK = ReceiverNecessityTask(system_message="system", parser_contract="qwen-thinking")
PARSER_CONTRACTS = {
    experiment.backbone.model: experiment.backbone.parser_contract
    for experiment in map(load_experiment, EXPERIMENTS.glob("receiver-necessity-*.toml"))
}


@pytest.mark.parametrize("fixture", judger_outputs("registry"), ids=fixture_id)
def test_each_parser_path_parses_as_expected(fixture: dict[str, Any]) -> None:
    parse = parse_final_label(
        fixture["raw_prediction"],
        cap_hit=fixture["cap_hit"],
        contract=PARSER_CONTRACTS[fixture["model"]],
    )
    assert (parse.label, parse.reason, parse.label == fixture["gold"]) == (
        fixture["prediction"],
        fixture["parse_reason"],
        fixture["correct"],
    )


def test_the_dataset_loads_and_names_cyclic_donors() -> None:
    items = dataset_items(TASK)
    assert len(items) == 500
    for start in range(0, 500, 20):
        assert donors_from_metadata(items[start : start + 20]) == cyclic_donors(20)


def test_the_prose_dataset_loads_and_names_cyclic_donors() -> None:
    items = dataset_items(TASK, PROSE_DATASET)
    assert len(items) == 500
    assert {type(item) for item in items} == {ProseItem}
    for start in range(0, 500, 20):
        assert donors_from_metadata(items[start : start + 20]) == cyclic_donors(20)


@pytest.mark.parametrize("arm_name", sorted(PAPER_ARMS["calibrated"]))
@pytest.mark.parametrize(("dataset", "noun"), [(DATASET, "registry"), (PROSE_DATASET, "document")])
def test_private_text_visibility_follows_the_arm(dataset: Path, noun: str, arm_name: str) -> None:
    item = dataset_items(TASK, dataset)[0]
    arm = PAPER_ARMS["calibrated"][arm_name]
    assert arm.sender_source is not None
    prompts: dict[Role, str] = {
        role: TASK.messages(item, role=role, arm=arm)[1]["content"]
        for role in ("planner", "critic", "refiner", "judger")
    }
    true_text = item.private_text("true_private")
    no_private_text = item.private_text("intact_no_private")
    assert item.private_text(arm.sender_source) in prompts["planner"]
    assert f"Private {noun} available only to you:" in prompts["planner"]
    for role in ("critic", "refiner"):
        assert true_text not in prompts[role]
        assert no_private_text not in prompts[role]
    assert (true_text in prompts["judger"]) == (arm.receiver_access == "true_private")
    telemetry = TASK.telemetry(item, arm=arm, prompts=prompts)
    assert telemetry[f"judger_has_visible_true_{noun}"] == (arm.receiver_access == "true_private")
    assert telemetry[f"planner_prompt_has_true_{noun}"] == (arm.sender_source == "true_private")


def test_scoring_needs_a_parsed_gold_label() -> None:
    item = dataset_items(TASK)[0]
    assert TASK.score(f"FINAL: {item.gold}", item, cap_hit=False).correct
    assert not TASK.score(f"FINAL: {item.gold}", item, cap_hit=True).correct
