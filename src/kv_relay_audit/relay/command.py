"""The ``run`` command's generation side: the only part of the command line that needs
torch and transformers, so only that command imports it."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
import transformers

from kv_relay_audit.backbone.loading import load_backbone
from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.contracts.experiment import RelayExperimentSpec
from kv_relay_audit.jsonl import open_ledger
from kv_relay_audit.relay.runner import build_relay, run_experiment
from kv_relay_audit.runtime import runtime_environment
from kv_relay_audit.tasks.base import ItemT, Task


def run_arm(
    *,
    experiment: RelayExperimentSpec,
    task: Task[ItemT],
    arm: Arm,
    seed: int,
    batches: Sequence[Sequence[ItemT]],
    device_name: str,
    ledger: Path,
) -> None:
    device = torch.device(device_name)
    transformers.set_seed(seed)
    relay = build_relay(experiment, load_backbone(experiment.backbone, device), task)
    with open_ledger(ledger) as write:
        run_experiment(
            experiment=experiment,
            arm=arm,
            seed=seed,
            runtime=runtime_environment(device),
            relay=relay,
            batches=batches,
            write=write,
        )
