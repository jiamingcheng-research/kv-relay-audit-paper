"""MedQA's examples as the shipped spec selects them from a stand-in for its Hub split."""

from __future__ import annotations

from collections.abc import Sequence

import datasets
import pytest

from kv_relay_audit.contracts.experiment import load_experiment
from kv_relay_audit.tasks.benchmarks import MEDQA
from kv_relay_audit.tasks.medqa import select_medqa_items
from kv_relay_audit.tasks.natural import NaturalItem, NaturalTask
from kv_relay_audit.tasks.records import experiment_batches
from tests.support.experiments import synthetic_record
from tests.support.paths import EXPERIMENTS

MEDQA_SPEC = EXPERIMENTS / "medqa-qwen3-8b.toml"


def _use_medqa_source(monkeypatch: pytest.MonkeyPatch, indices: Sequence[int]) -> None:
    def load(repo: str, config: str, *, split: str, revision: str) -> datasets.Dataset:
        assert (repo, config, split) == ("openlifescienceai/medqa", "default", "test")
        assert revision
        return datasets.Dataset.from_list([synthetic_record("medqa", i) for i in indices])

    monkeypatch.setattr(datasets, "load_dataset", load)


@pytest.fixture
def medqa_source(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_medqa_source(monkeypatch, range(500, -1, -1))


def _medqa_items() -> list[NaturalItem]:
    experiment = load_experiment(MEDQA_SPEC)
    task = NaturalTask(
        MEDQA, system_message="", parser_contract=experiment.backbone.parser_contract
    )
    batches = experiment_batches(experiment, task, experiment_dir=MEDQA_SPEC.parent)
    return [item for batch in batches for item in batch]


@pytest.mark.usefixtures("medqa_source")
def test_medqa_sorts_ids_before_selecting_and_retains_source_positions() -> None:
    items = _medqa_items()
    assert len(items) == 500
    assert [item.example_id for item in items[:2]] == ["medqa-test-0", "medqa-test-1"]
    assert items[2].question == "Case 10?\nA. w\nB. x\nC. y\nD. z"
    assert items[2].gold == "C"
    assert items[2].metadata.model_dump() == {
        "dataset_example_id": "medqa-test-0002",
        "source_id": "source-10",
        "source_row_index": 490,
        "selected_position": 2,
        "batch_index": 0,
        "batch_offset": 2,
    }
    assert items[-1].metadata.model_dump() == {
        "dataset_example_id": "medqa-test-0499",
        "source_id": "source-98",
        "source_row_index": 402,
        "selected_position": 499,
        "batch_index": 24,
        "batch_offset": 19,
    }


def test_medqa_rejects_duplicate_ids_before_selection() -> None:
    records = [{"id": "a", "data": {}}, {"id": "b", "data": {}}, {"id": " b ", "data": {}}]
    with pytest.raises(ValueError, match="MedQA source IDs must be unique"):
        select_medqa_items(records, split="test", max_samples=1, batch_size=1)


@pytest.mark.parametrize("source_id", ["  ", 7])
def test_medqa_rejects_empty_or_non_string_ids(source_id: object) -> None:
    with pytest.raises(ValueError, match="MedQA source IDs must be non-empty strings"):
        select_medqa_items(
            [{"id": source_id, "data": {}}], split="test", max_samples=None, batch_size=1
        )
