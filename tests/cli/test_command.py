from __future__ import annotations

import json
from pathlib import Path

import pytest

from kv_relay_audit.analysis.aggregate import read_aggregate
from kv_relay_audit.cli import main
from kv_relay_audit.contracts.arms import PAPER_ARMS
from kv_relay_audit.contracts.design import LocalDataset
from kv_relay_audit.contracts.experiment import BackboneFamily, load_experiment
from kv_relay_audit.jsonl import read_ledger
from kv_relay_audit.tasks.receiver_necessity import ReceiverNecessityTask
from tests.support.commands import run_native
from tests.support.experiments import dataset_items, write_experiment
from tests.support.paths import EXPERIMENTS, PRIMARY_EXPERIMENT

PRIMARY_ARMS = load_experiment(PRIMARY_EXPERIMENT).arms


FACTORIAL_EXPERIMENT = EXPERIMENTS / "receiver-necessity-factorial-qwen3-8b.toml"
LATENT_ONLY_EXPERIMENT = EXPERIMENTS / "receiver-necessity-latent-only-qwen3-8b.toml"
PROSE_EXPERIMENT = EXPERIMENTS / "receiver-necessity-prose-qwen3-8b.toml"


@pytest.mark.parametrize(
    ("base", "arm_name"),
    [(PRIMARY_EXPERIMENT, arm) for arm in PRIMARY_ARMS]
    + [(FACTORIAL_EXPERIMENT, arm) for arm in ("direct_text_true_private", "direct_text_deranged")]
    + [(LATENT_ONLY_EXPERIMENT, "constrained_deranged_private")],
    ids=lambda value: value.stem if isinstance(value, Path) else value,
)
def test_the_command_runs_one_batch_of_each_registry_arm(
    tmp_path: Path, tiny_qwen3: Path, base: Path, arm_name: str
) -> None:
    experiment = write_experiment(tmp_path, model=tiny_qwen3, base=base)
    ledger = tmp_path / "ledger.jsonl"
    run_native(experiment, arm_name, ledger)

    records = read_ledger(ledger)
    with ledger.open(encoding="utf-8") as handle:
        config = json.loads(next(handle))["identity"]["config"]
    assert config["cell"] == records[0].identity.config.experiment.model_dump(mode="json")
    assert "experiment" not in config
    items = dataset_items(ReceiverNecessityTask(system_message="", parser_contract="qwen-thinking"))
    assert [record.identity.example_id for record in records] == [
        item.example_id for item in items[:20]
    ]
    arm = PAPER_ARMS["calibrated"][arm_name]
    assert arm.transform is not None
    transform = arm.transform
    expected_sources = [(row + 1) % 20 if transform == "deranged" else row for row in range(20)]
    events = [record.receiver.cache_intervention_event for record in records]
    assert all(event is not None for event in events)
    for row, (record, event) in enumerate(zip(records, events, strict=True)):
        assert event is not None
        assert [step.transform for step in event.steps] == [transform]
        assert event.steps[0].source_row_index == expected_sources[row]
        assert event.position_source_row_index == expected_sources[row]
        assert event.steps[0].rows == ((0, event.pre_mask_shape[0]),)
        assert [relay.producer_role for relay in record.hidden.relay_events] == [
            "planner",
            "critic",
            "refiner",
        ]
        assert record.receiver.cache_source == arm.sender_source
        telemetry = record.receiver.task_telemetry
        assert telemetry["planner_prompt_has_true_registry"] == (
            arm.sender_source == "true_private"
        )
        assert telemetry["planner_prompt_has_no_private_registry"] == (
            arm.sender_source == "intact_no_private"
        )
        assert telemetry["judger_prompt_has_true_registry"] == (
            arm.receiver_access == "true_private"
        )
        assert 0 < len(record.outcome.generated_token_ids) <= 5
        assert record.identity.config.arm == arm_name
    if transform == "zero":
        assert {event.post_kv_nonzero_count for event in events if event is not None} == {0}


@pytest.mark.parametrize(
    ("experiment_name", "family"),
    [("receiver-necessity-mistral-nemo", "mistral"), ("receiver-necessity-phi4", "phi3")],
)
def test_the_other_backbones_registry_experiments_run_their_own_dataset(
    tmp_path: Path,
    tiny_backbones: dict[BackboneFamily, Path],
    experiment_name: str,
    family: BackboneFamily,
) -> None:
    base = EXPERIMENTS / f"{experiment_name}.toml"
    experiment = write_experiment(tmp_path, model=tiny_backbones[family], base=base, family=family)
    ledger = tmp_path / "ledger.jsonl"
    run_native(experiment, "constrained_deranged_private", ledger)

    dataset = load_experiment(base).task.dataset
    assert isinstance(dataset, LocalDataset)
    task = ReceiverNecessityTask(system_message="", parser_contract="final-line-last")
    items = dataset_items(task, EXPERIMENTS / dataset.file)
    assert [record.identity.example_id for record in read_ledger(ledger)] == [
        item.example_id for item in items[:20]
    ]


@pytest.mark.parametrize("arm_name", load_experiment(PROSE_EXPERIMENT).arms)
def test_the_prose_experiment_runs_one_batch_of_each_arm(
    tmp_path: Path, tiny_qwen3: Path, arm_name: str
) -> None:
    experiment = write_experiment(
        tmp_path, model=tiny_qwen3, base=PROSE_EXPERIMENT, greedy=False, per_instance=True
    )
    ledger = tmp_path / "ledger.jsonl"
    run_native(experiment, arm_name, ledger)

    arm = PAPER_ARMS["calibrated"][arm_name]
    records = read_ledger(ledger)
    assert len(records) == 20
    for row, record in enumerate(records):
        telemetry = record.receiver.task_telemetry
        assert telemetry["receiver_dataset_schema"] == "receiver-necessity-prose-v1"
        assert telemetry["planner_prompt_has_true_document"] == (
            arm.sender_source == "true_private"
        )
        assert telemetry["judger_prompt_has_true_document"] == (
            arm.receiver_access == "true_private"
        )
        event = record.receiver.cache_intervention_event
        assert event is not None
        assert event.position_source_row_index == ((row + 1) % 20 if arm.needs_donors else row)


def test_a_second_run_appends_and_greedy_decoding_repeats(tmp_path: Path, tiny_qwen3: Path) -> None:
    experiment = write_experiment(tmp_path, model=tiny_qwen3)
    ledger = tmp_path / "ledger.jsonl"
    run_native(experiment, "true_private", ledger)
    run_native(experiment, "true_private", ledger)
    records = read_ledger(ledger)
    assert len(records) == 40
    assert [record.outcome.generated_token_ids for record in records[:20]] == [
        record.outcome.generated_token_ids for record in records[20:]
    ]


@pytest.mark.parametrize("per_instance", [False, True])
def test_sampled_decoding_repeats_under_the_same_receiver_seed(
    tmp_path: Path, tiny_qwen3: Path, per_instance: bool
) -> None:
    experiment = write_experiment(
        tmp_path, model=tiny_qwen3, greedy=False, per_instance=per_instance, max_new_tokens=8
    )
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    run_native(experiment, "zero", first)
    run_native(experiment, "zero", second)
    assert [record.outcome.generated_token_ids for record in read_ledger(first)] == [
        record.outcome.generated_token_ids for record in read_ledger(second)
    ]


def test_the_command_rejects_a_seed_the_experiment_does_not_list(
    tmp_path: Path, tiny_qwen3: Path
) -> None:
    experiment = write_experiment(tmp_path, model=tiny_qwen3)
    with pytest.raises(ValueError, match="receiver seeds"):
        run_native(experiment, "zero", tmp_path / "l", seed=7)
    with pytest.raises(ValueError, match="has no arm"):
        run_native(experiment, "direct_text_deranged", tmp_path / "l")


def test_a_dataset_that_does_not_fill_the_geometry_is_rejected(
    tmp_path: Path, tiny_qwen3: Path
) -> None:
    experiment = write_experiment(tmp_path, model=tiny_qwen3)
    experiment.write_text(
        experiment.read_text(encoding="utf-8").replace("batches = 25", "batches = 24"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="the dataset has 500 examples"):
        run_native(experiment, "zero", tmp_path / "l.jsonl")


def test_the_aggregate_command_counts_this_repositorys_ledgers(
    tmp_path: Path, tiny_qwen3: Path
) -> None:
    experiment = write_experiment(tmp_path, model=tiny_qwen3)
    ledgers = [tmp_path / "runs" / f"{arm}.jsonl" for arm in ("true_private", "zero")]
    for ledger in ledgers:
        run_native(experiment, ledger.stem, ledger)
    out = tmp_path / "aggregate.json"

    main(
        [
            "aggregate",
            "experiment",
            "--format",
            "kv-relay-audit",
            "--out",
            str(out),
            *map(str, ledgers),
        ]
    )

    aggregate = read_aggregate(out)
    assert aggregate.sources == ("true_private.jsonl", "zero.jsonl")
    records = {ledger.stem: read_ledger(ledger) for ledger in ledgers}
    for arm, arm_records in records.items():
        run = aggregate.run(42, arm)
        assert run.examples == 20
        assert run.batch_examples == (20,)
        assert run.correct == sum(record.outcome.correct for record in arm_records)
    pair = aggregate.pair(42, "true_private", "zero")
    assert pair.examples == 20


def test_runs_appended_to_one_ledger_each_count_their_batches_from_zero(
    tmp_path: Path, tiny_qwen3: Path
) -> None:
    experiment = write_experiment(tmp_path, model=tiny_qwen3)
    ledger = tmp_path / "ledger.jsonl"
    for arm in ("true_private", "zero"):
        run_native(experiment, arm, ledger)
    out = tmp_path / "aggregate.json"

    main(["aggregate", "experiment", "--format", "kv-relay-audit", "--out", str(out), str(ledger)])

    aggregate = read_aggregate(out)
    assert [run.batch_examples for run in aggregate.runs] == [(20,), (20,)]
