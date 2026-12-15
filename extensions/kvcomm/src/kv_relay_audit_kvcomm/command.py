"""The ``run`` command: two copies of the checkpoint, KVComm's communicator, one arm."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.contracts.kvcomm import KVCommExperimentSpec, KVCommRunConfig
from kv_relay_audit.jsonl import open_ledger
from kv_relay_audit.runtime import runtime_environment
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem, ReceiverNecessityTask
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_relay_audit_kvcomm.runner import Communicator, run_arm
from kv_relay_audit_kvcomm.upstream import communicator_class, qa_prompts


def load_communicator(
    experiment: KVCommExperimentSpec, *, baseline_root: Path, device: torch.device
) -> Communicator:
    checkpoint, settings = experiment.model, experiment.communicator
    checkout = experiment.kvcomm.path(baseline_root)
    upstream_class = communicator_class(checkout)
    prompts = qa_prompts(checkout)
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint.model, revision=checkpoint.revision, use_fast=True
    )
    models = [
        AutoModelForCausalLM.from_pretrained(
            checkpoint.model,
            revision=checkpoint.revision,
            device_map={"": device},
            torch_dtype=checkpoint.dtype,
            attn_implementation=settings.attn_implementation,
        ).eval()
        for _ in ("sender", "receiver")
    ]
    upstream = upstream_class(
        *models,
        settings.layer_from,
        settings.layer_to,
        layers_list=list(settings.layers),
        top_layers=settings.top_layers,
        apply_attn_tracer=False,
        shift_back=False,
    ).to(device)
    return Communicator(upstream=upstream, tokenizer=tokenizer, prompts=prompts)


def run(
    experiment: KVCommExperimentSpec,
    *,
    arm: Arm,
    seed: int,
    task: ReceiverNecessityTask,
    batches: Sequence[Sequence[ReceiverItem]],
    baseline_root: Path,
    ledger: Path,
    device_name: str,
) -> None:
    """Appends one record per example of ``batches`` to ``ledger``, in order."""
    device = torch.device(device_name)
    config = KVCommRunConfig(
        experiment=experiment, arm=arm.name, runtime=runtime_environment(device)
    )
    communicator = load_communicator(experiment, baseline_root=baseline_root, device=device)
    with open_ledger(ledger) as write:
        run_arm(
            communicator, arm=arm, config=config, seed=seed, task=task, batches=batches, write=write
        )
