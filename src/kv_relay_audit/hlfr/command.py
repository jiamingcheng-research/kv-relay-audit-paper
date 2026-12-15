"""The bolt-on commands' generation side, which needs torch and transformers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
import transformers

from kv_relay_audit.backbone.loading import load_backbone
from kv_relay_audit.contracts.hlfr import HLFRExperimentRecord, HLFRExperimentSpec, HLFRRunConfig
from kv_relay_audit.hlfr.items import hlfr_items
from kv_relay_audit.hlfr.runner import (
    hlfr_experiment_batches,
    run_hlfr_experiment,
    run_random_token,
)
from kv_relay_audit.hlfr.task_rules import HLFRItem
from kv_relay_audit.jsonl import open_ledger, read_jsonl
from kv_relay_audit.runtime import runtime_environment


def run_hlfr(
    *,
    experiment: HLFRExperimentSpec,
    batches: Sequence[Sequence[HLFRItem]],
    device_name: str,
    critic_device_name: str,
    ledger: Path,
) -> None:
    device = torch.device(device_name)
    critic_device = torch.device(critic_device_name)
    transformers.set_seed(experiment.seed)
    config = HLFRRunConfig(
        experiment=experiment,
        runtime=runtime_environment(device),
        critic_runtime=runtime_environment(critic_device),
    )
    editor = load_backbone(experiment.editor, device)
    critic = load_backbone(experiment.critic, critic_device)
    with open_ledger(ledger) as write:
        run_hlfr_experiment(
            config=config, editor=editor, critic=critic, batches=batches, write=write
        )


def run_random_token_follow_up(
    *, experiment: HLFRExperimentSpec, hlfr_ledger: Path, device_name: str, ledger: Path
) -> None:
    batches = hlfr_experiment_batches(experiment, read_jsonl(hlfr_ledger, HLFRExperimentRecord))
    device = torch.device(device_name)
    transformers.set_seed(experiment.seed)
    config = HLFRRunConfig(
        experiment=experiment, runtime=runtime_environment(device), critic_runtime=None
    )
    editor = load_backbone(experiment.editor, device)
    with open_ledger(ledger) as write:
        run_random_token(config=config, editor=editor, batches=batches, write=write)


def hlfr_batches(
    experiment: HLFRExperimentSpec, experiment_path: Path
) -> tuple[Sequence[HLFRItem], ...]:
    from kv_relay_audit.tasks.records import dataset_records

    records = dataset_records(
        experiment.task.dataset, experiment.task.split, experiment_dir=experiment_path.parent
    )
    return experiment.batched(hlfr_items(experiment.task, records))
