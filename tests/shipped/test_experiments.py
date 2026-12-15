from __future__ import annotations

from pathlib import Path

import pytest
import tomli
from pydantic import ValidationError

from kv_relay_audit.contracts.c2c import load_c2c_experiment
from kv_relay_audit.contracts.design import ExperimentDesign, LocalDataset
from kv_relay_audit.contracts.donors import DONOR_POLICIES
from kv_relay_audit.contracts.experiment import Decoding, RelayExperimentSpec, load_experiment
from kv_relay_audit.contracts.kvcomm import load_kvcomm_experiment
from kv_relay_audit.tasks.receiver_necessity import ReceiverNecessityTask
from kv_relay_audit.tasks.records import experiment_batches
from kv_relay_audit.tasks.registry import task_for_experiment
from tests.support.paths import (
    C2C_PROSE,
    C2C_REGISTRY,
    EXPERIMENTS,
    KVCOMM_EXPERIMENT,
    PRIMARY_EXPERIMENT,
)


def _primary() -> dict:
    with PRIMARY_EXPERIMENT.open("rb") as handle:
        return tomli.load(handle)


def test_the_primary_experiment_parses() -> None:
    experiment = load_experiment(PRIMARY_EXPERIMENT)
    assert experiment.geometry.examples == 500
    assert experiment.arm("constrained_deranged_private").needs_donors
    assert isinstance(experiment.task.dataset, LocalDataset)
    assert (PRIMARY_EXPERIMENT.parent / experiment.task.dataset.file).is_file()


@pytest.mark.parametrize("path", sorted(EXPERIMENTS.glob("*.toml")), ids=lambda path: path.stem)
def test_every_experiment_is_named_after_its_file_and_its_shipped_dataset_fills_it(
    path: Path,
) -> None:
    experiment = load_experiment(path)
    assert experiment.name == path.stem
    if isinstance(experiment.task.dataset, LocalDataset):
        task = task_for_experiment(experiment)
        batches = experiment_batches(experiment, task, experiment_dir=path.parent)
        assert len(batches) == experiment.geometry.batches


def test_deranged_arms_need_twenty_example_batches() -> None:
    spec = _primary()
    spec["geometry"] |= {"batch_size": 4, "batches": 125}
    with pytest.raises(ValidationError, match="need batch_size 20"):
        RelayExperimentSpec.model_validate(spec)
    spec["arms"] = ["true_private", "zero"]
    RelayExperimentSpec.model_validate(spec)


def test_experiments_reject_unknown_arms() -> None:
    spec = _primary()
    spec["arms"] = ["true_private", "unknown_arm"]
    with pytest.raises(ValidationError, match="unknown calibrated arms"):
        RelayExperimentSpec.model_validate(spec)


def test_sampling_settings_are_checked() -> None:
    with pytest.raises(ValidationError, match="temperature"):
        Decoding.model_validate({"max_new_tokens": 8, "sampling": {"top_p": 0.95}})
    with pytest.raises(ValidationError, match="top_p"):
        Decoding.model_validate(
            {"max_new_tokens": 8, "sampling": {"temperature": 0.6, "top_p": 1.5}}
        )
    assert Decoding(max_new_tokens=8).sampling is None


def test_natural_tasks_cannot_select_donors_from_metadata() -> None:
    experiment = load_experiment(EXPERIMENTS / "gsm8k-qwen3-8b.toml")
    with pytest.raises(ValidationError, match="natural tasks have no donor metadata"):
        RelayExperimentSpec.model_validate(experiment.model_dump() | {"donor_policy": "metadata"})


@pytest.mark.parametrize(
    ("path", "experiment"),
    [
        pytest.param(path, load(path), id=path.stem)
        for path, load in (
            (C2C_REGISTRY, load_c2c_experiment),
            (C2C_PROSE, load_c2c_experiment),
            (KVCOMM_EXPERIMENT, load_kvcomm_experiment),
        )
    ],
)
def test_every_extension_experiment_is_named_after_its_file_and_its_dataset_names_its_donors(
    path: Path, experiment: ExperimentDesign
) -> None:
    assert experiment.name == path.stem
    task = ReceiverNecessityTask(system_message="", parser_contract="qwen-thinking")
    batches = experiment_batches(experiment, task, experiment_dir=path.parent)
    assert len(batches) == experiment.geometry.batches
    donors = DONOR_POLICIES[experiment.donor_policy](batches[0])
    assert donors.batch_size == experiment.geometry.batch_size
    assert not experiment.test_data_accessed
