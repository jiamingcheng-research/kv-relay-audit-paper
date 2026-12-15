from __future__ import annotations

from pathlib import Path

import pytest

from kv_relay_audit.contracts.arms import PAPER_ARMS
from kv_relay_audit.contracts.experiment import BackboneFamily, load_experiment
from kv_relay_audit.jsonl import read_ledger
from tests.support.commands import run_native
from tests.support.experiments import write_natural_experiment

NATURAL_ARMS = sorted(PAPER_ARMS["natural"])


@pytest.mark.parametrize("arm_name", NATURAL_ARMS)
@pytest.mark.parametrize(
    "experiment_name", ["gsm8k-qwen3-8b", "arc-challenge-qwen3-8b", "medqa-qwen3-8b"]
)
def test_the_command_runs_one_batch_of_each_natural_arm(
    tmp_path: Path, tiny_qwen3: Path, experiment_name: str, arm_name: str
) -> None:
    path = write_natural_experiment(tmp_path, experiment_name, tiny_qwen3)
    experiment = load_experiment(path)
    ledger = tmp_path / "ledger.jsonl"
    run_native(path, arm_name, ledger, seed=experiment.seeds[0])

    records = read_ledger(ledger)
    assert [record.identity.example_id for record in records] == [
        f"{experiment.task.name}-{experiment.task.split}-{index}" for index in range(20)
    ]
    assert {record.identity.benchmark for record in records} == {experiment.task.name}
    arm = PAPER_ARMS["natural"][arm_name]
    events = [record.receiver.cache_intervention_event for record in records]
    if arm.transform is None:
        assert events == [None] * 20
        assert all(record.hidden.relay_events == () for record in records)
        return
    transform = arm.transform
    for row, event in enumerate(events):
        assert event is not None
        assert [step.transform for step in event.steps] == [transform]
        assert event.position_source_row_index == (
            (row + 1) % 20 if transform == "deranged" else row
        )


def test_the_mistral_nemo_experiment_runs_on_a_mistral_backbone(
    tmp_path: Path, tiny_backbones: dict[BackboneFamily, Path]
) -> None:
    path = write_natural_experiment(
        tmp_path, "gsm8k-mistral-nemo", tiny_backbones["mistral"], family="mistral"
    )
    ledger = tmp_path / "ledger.jsonl"
    run_native(path, "deranged", ledger, seed=load_experiment(path).seeds[0])
    assert len(read_ledger(ledger)) == 20
