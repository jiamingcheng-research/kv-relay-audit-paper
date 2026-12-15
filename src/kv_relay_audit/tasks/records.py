"""Dataset records for an experiment's task: a JSONL file shipped with the repository, or a
pinned Hugging Face dataset revision."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import datasets

from kv_relay_audit.contracts.design import ExperimentDesign, HubDataset, LocalDataset
from kv_relay_audit.jsonl import read_json_lines
from kv_relay_audit.tasks.base import ItemT, Task


def _hub_records(dataset: HubDataset, split: str) -> list[dict[str, Any]]:
    hub = datasets.load_dataset(
        dataset.repo, dataset.config, split=split, revision=dataset.revision
    )
    if not isinstance(hub, datasets.Dataset):
        raise TypeError(f"expected one split of {dataset.repo}, got {type(hub).__name__}")
    return hub.to_list()


def dataset_records(
    dataset: LocalDataset | HubDataset, split: str, *, experiment_dir: Path
) -> list[dict[str, Any]]:
    """Every record of ``dataset``'s ``split``, in dataset order; a local file is one split."""
    if isinstance(dataset, LocalDataset):
        return read_json_lines(experiment_dir / dataset.file)
    return _hub_records(dataset, split)


def experiment_batches(
    experiment: ExperimentDesign, task: Task[ItemT], *, experiment_dir: Path
) -> tuple[Sequence[ItemT], ...]:
    """Batches of ``task`` items; dataset paths are relative to ``experiment_dir``."""
    records = dataset_records(
        experiment.task.dataset, experiment.task.split, experiment_dir=experiment_dir
    )
    return experiment.batched(task.experiment_items(experiment, records))
