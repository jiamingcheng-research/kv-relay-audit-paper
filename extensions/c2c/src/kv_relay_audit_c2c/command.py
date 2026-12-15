"""The ``run`` command: load the pair and the projectors, then write one document per batch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from kv_relay_audit.contracts.c2c import (
    C2CArmRun,
    C2CBatchIdentity,
    C2CExperimentSpec,
    C2CProseBatch,
    C2CRegistryBatch,
    C2CRunConfig,
)
from kv_relay_audit.contracts.experiment import Checkpoint
from kv_relay_audit.jsonl import write_new_json
from kv_relay_audit.runtime import runtime_environment
from kv_relay_audit.tasks.receiver_necessity import (
    ProseItem,
    ReceiverItem,
    ReceiverNecessityTask,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from transformers.modeling_utils import PreTrainedModel

from kv_relay_audit_c2c.runner import Models, run_batch
from kv_relay_audit_c2c.upstream import experiment_fuser


def _load(
    checkpoint: Checkpoint, device: torch.device
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint.model, revision=checkpoint.revision, use_fast=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint.model, revision=checkpoint.revision, torch_dtype=checkpoint.dtype
    )
    return model.to(device).eval(), tokenizer


def load_models(
    experiment: C2CExperimentSpec, *, baseline_root: Path, device: torch.device
) -> Models:
    fuser = experiment_fuser(experiment, baseline_root, device)
    receiver, receiver_tokenizer = _load(experiment.receiver, device)
    sender, sender_tokenizer = _load(experiment.sender, device)
    return Models(
        receiver=receiver,
        receiver_tokenizer=receiver_tokenizer,
        sender=sender,
        sender_tokenizer=sender_tokenizer,
        fuser=fuser,
    )


def batch_document(
    items: Sequence[ReceiverItem],
    arms: tuple[C2CArmRun, ...],
    *,
    batch_index: int,
    seed: int,
    config: C2CRunConfig,
) -> C2CRegistryBatch | C2CProseBatch:
    """The layout of the batch's surface: each is the one its reader takes."""
    test_data_accessed = config.experiment.test_data_accessed
    if isinstance(items[0], ProseItem):
        return C2CProseBatch(
            receiver_seed=seed,
            test_data_accessed=test_data_accessed,
            batch_index=batch_index,
            config=config,
            arms=arms,
        )
    return C2CRegistryBatch(
        identity=C2CBatchIdentity(
            receiver_seed=seed, test_data_accessed=test_data_accessed, config=config
        ),
        batch_index=batch_index,
        arms=arms,
    )


def run(
    experiment: C2CExperimentSpec,
    *,
    seed: int,
    task: ReceiverNecessityTask,
    batches: Mapping[int, Sequence[ReceiverItem]],
    baseline_root: Path,
    out: Path,
    device_name: str,
) -> None:
    """Writes ``out/seed-<seed>/batch-<index>.json`` for each of ``batches``, by index; an
    existing document is never replaced."""
    paths = {index: out / f"seed-{seed}" / f"batch-{index:02d}.json" for index in batches}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"the run would replace {existing}")
    device = torch.device(device_name)
    config = C2CRunConfig(experiment=experiment, runtime=runtime_environment(device))
    models = load_models(experiment, baseline_root=baseline_root, device=device)
    for index, items in batches.items():
        arms = run_batch(experiment, models, task, items, batch_index=index, seed=seed)
        document = batch_document(items, arms, batch_index=index, seed=seed, config=config)
        write_new_json(document, paths[index])
