"""Run one arm of an experiment for one receiver seed, batch by batch, into a ledger."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence

import torch
from transformers import PretrainedConfig

from kv_relay_audit.backbone.loading import Backbone
from kv_relay_audit.cache.transform import RelayedCache
from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.contracts.donors import batch_donors
from kv_relay_audit.contracts.experiment import RelayExperimentSpec
from kv_relay_audit.contracts.ledger import (
    BatchTiming,
    Hidden,
    Identity,
    KVShape,
    LedgerRecord,
    Outcome,
    Receiver,
    RelayEvent,
    RunConfig,
    Timing,
    Visible,
    relay_event,
)
from kv_relay_audit.contracts.runtime import RuntimeEnvironment
from kv_relay_audit.relay.generation import latent_target_norm
from kv_relay_audit.relay.latentmas import (
    RECEIVER_ROLE,
    SENDER_ROLES,
    LatentMASRelay,
    ReceiverPass,
    ReceiverResult,
    RelayContribution,
    SenderPass,
)
from kv_relay_audit.relay.sampling import sampling_seeds
from kv_relay_audit.tasks.base import ItemT, Role, Task


def build_relay(
    experiment: RelayExperimentSpec, backbone: Backbone, task: Task[ItemT]
) -> LatentMASRelay[ItemT]:
    return LatentMASRelay(
        backbone=backbone,
        task=task,
        latent_steps=experiment.geometry.latent_steps,
        latent_target_norm=latent_target_norm(backbone.input_embedding),
        interface=experiment.geometry.interface,
        decoding=experiment.decoding,
    )


def kv_shape(config: PretrainedConfig, dtype: torch.dtype) -> KVShape:
    """One cache row's layout; ``head_dim`` falls back to hidden size over attention heads."""
    return KVShape(
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=getattr(config, "head_dim", None)
        or config.hidden_size // config.num_attention_heads,
        bytes_per_element=dtype.itemsize,
        dtype=str(dtype).removeprefix("torch."),
    )


def _row_prompts(sender: SenderPass | None, receiver: ReceiverPass, row: int) -> dict[Role, str]:
    """Every role's prompt for one example, senders first."""
    role_prompts = (() if sender is None else sender.prompts) + (receiver.prompts,)
    return {prompts.role: prompts.prompts[row] for prompts in role_prompts}


def _relay_events(
    contributions: Sequence[RelayContribution], shape: KVShape, row: int
) -> tuple[RelayEvent, ...]:
    return tuple(
        relay_event(
            producer_role=contribution.role,
            shape=shape,
            prompt_rows=contribution.prompt_rows[row],
            latent_rows=contribution.latent_rows,
            padded_rows_added=contribution.padded_rows_added,
            cache_rows_after=contribution.cache_rows_after,
        )
        for contribution in contributions
    )


def _receiver(
    *,
    arm: Arm,
    task: Task[ItemT],
    item: ItemT,
    result: ReceiverResult,
    prompts: Mapping[Role, str],
) -> Receiver:
    return Receiver(
        arm=arm.name,
        cache_source=arm.sender_source,
        relay_has_true_private=arm.sender_source == "true_private",
        parse_passed=result.score.parse_passed,
        parse_reason=result.score.parse_reason,
        generation_cap_hit=result.generation.cap_hit,
        judger_generated_tokens=len(result.generation.token_ids),
        example_id=item.example_id,
        example_metadata=item.metadata.model_dump(mode="json"),
        cache_intervention_event=result.cache_transform_event,
        task_telemetry=task.telemetry(item, arm=arm, prompts=prompts),
    )


def _records(
    *,
    identity: Callable[[str], Identity],
    arm: Arm,
    task: Task[ItemT],
    shape: KVShape,
    items: Sequence[ItemT],
    sender: SenderPass | None,
    receiver: ReceiverPass,
    wall_sec: float,
) -> list[LedgerRecord]:
    contributions = () if sender is None else sender.contributions
    ttft_per_role_sec = {} if receiver.ttft_sec is None else {RECEIVER_ROLE: receiver.ttft_sec}
    return [
        LedgerRecord(
            identity=identity(item.example_id),
            visible=Visible(
                generated_tokens_per_role={
                    **dict.fromkeys(SENDER_ROLES, 0),
                    RECEIVER_ROLE: len(result.generation.token_ids),
                },
                text_bytes_relayed=0,
            ),
            hidden=Hidden.of_relay_events(_relay_events(contributions, shape, row)),
            timing=Timing(ttft_per_role_sec=ttft_per_role_sec, e2e_sec=wall_sec / len(items)),
            outcome=Outcome(
                prediction=result.score.prediction,
                correct=result.score.correct,
                raw_prediction=result.generation.text,
                generated_token_ids=result.generation.token_ids,
            ),
            batch=BatchTiming(size=len(items), wall_sec=wall_sec),
            receiver=_receiver(
                arm=arm,
                task=task,
                item=item,
                result=result,
                prompts=_row_prompts(sender, receiver, row),
            ),
        )
        for row, (item, result) in enumerate(zip(items, receiver.results, strict=True))
    ]


def run_experiment(
    *,
    experiment: RelayExperimentSpec,
    arm: Arm,
    seed: int,
    runtime: RuntimeEnvironment,
    relay: LatentMASRelay[ItemT],
    batches: Sequence[Sequence[ItemT]],
    write: Callable[[LedgerRecord], None],
) -> None:
    """Relay each batch and write one record per example.

    ``batches`` starts at the experiment's first batch: a batch's position in it
    is the batch index its events record and its random cache seed derives from.
    """
    run_config = RunConfig(experiment=experiment, arm=arm.name, runtime=runtime)

    def identity(example_id: str) -> Identity:
        return Identity(
            benchmark=experiment.task.name,
            method="latent_mas",
            model=experiment.backbone.model,
            split=experiment.task.split,
            seed=seed,
            config=run_config,
            example_id=example_id,
        )

    model = relay.backbone.model
    shape = kv_shape(model.config, model.dtype)
    for batch_index, batch in enumerate(batches):
        started_at = time.perf_counter()
        sender = None
        relayed = None
        if arm.transform is not None:
            sender = relay.sender_pass(batch, arm)
            relayed = RelayedCache(
                state=sender.state,
                transform=arm.transform,
                batch_index=batch_index,
                intervention_seed=experiment.intervention_seed,
                donors=batch_donors(arm, experiment.donor_policy, batch),
            )
        receiver = relay.receiver_pass(
            batch,
            arm,
            relayed,
            sampling_seeds(experiment.decoding.sampling, seed, [item.example_id for item in batch]),
        )
        wall_sec = time.perf_counter() - started_at
        for record in _records(
            identity=identity,
            arm=arm,
            task=relay.task,
            shape=shape,
            items=batch,
            sender=sender,
            receiver=receiver,
            wall_sec=wall_sec,
        ):
            write(record)
