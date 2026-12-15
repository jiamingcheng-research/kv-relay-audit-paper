"""One batch of a C2C experiment under one receiver seed: every arm, in the seed's order.

The carriers are prefilled once per batch: the receiver's, and the sender's for each
sender source a fusing arm reads. Each arm then fuses its cache, prefills its
terminal turn on it, and decodes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kv_relay_audit.contracts.arms import SenderSource
from kv_relay_audit.contracts.c2c import C2CArmRun, C2CExample, C2CExperimentSpec
from kv_relay_audit.contracts.donors import DonorAssignment, batch_donors
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem, ReceiverNecessityTask
from transformers import PreTrainedTokenizerBase
from transformers.modeling_utils import PreTrainedModel

from kv_relay_audit_c2c.decoding import Continuation, continue_terminal, dynamic_cache, prefill
from kv_relay_audit_c2c.fusion import Carrier, FusedCache, fused_cache
from kv_relay_audit_c2c.padding import right_padded
from kv_relay_audit_c2c.streams import (
    ReceiverStreams,
    receiver_carrier,
    receiver_streams,
    sender_stream,
)
from kv_relay_audit_c2c.upstream import Fuser


@dataclass(frozen=True)
class Models:
    receiver: PreTrainedModel
    receiver_tokenizer: PreTrainedTokenizerBase
    sender: PreTrainedModel
    sender_tokenizer: PreTrainedTokenizerBase
    fuser: Fuser


@dataclass(frozen=True)
class _Batch:
    """A batch under one receiver seed, with the carriers every arm of it reads."""

    experiment: C2CExperimentSpec
    models: Models
    task: ReceiverNecessityTask
    items: Sequence[ReceiverItem]
    index: int
    seed: int
    receiver: Carrier
    senders: Mapping[SenderSource, Carrier]


def _carrier(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, rows: Sequence[Sequence[int]]
) -> Carrier:
    padded = right_padded(rows, pad_token_id=tokenizer.pad_token_id)
    cache = prefill(model, padded)
    return Carrier(layers=tuple(cache.to_legacy_cache()), lengths=padded.lengths)


@dataclass(frozen=True)
class _Fused:
    """What an example records of its fusion."""

    prefix_length: int
    sender_tokens: int | None
    donor_example_id: str | None


def _fusion_rows(
    fused: FusedCache, donors: DonorAssignment | None, items: Sequence[ReceiverItem]
) -> tuple[_Fused, ...]:
    return tuple(
        _Fused(
            prefix_length=prefix_length,
            sender_tokens=fused.sender_lengths[row] if fused.sender_lengths else None,
            donor_example_id=items[donors.sources[row]].example_id if donors else None,
        )
        for row, prefix_length in enumerate(fused.prefix_lengths)
    )


def _example(
    task: ReceiverNecessityTask,
    batch_index: int,
    item: ReceiverItem,
    *,
    stream: ReceiverStreams,
    continuation: Continuation,
    fused: _Fused,
) -> C2CExample:
    score = task.score(continuation.text, item, cap_hit=continuation.cap_hit)
    return C2CExample(
        example_id=item.example_id,
        batch_index=batch_index,
        gold=item.gold,
        output_text=continuation.text,
        generated_token_ids=continuation.token_ids,
        ended_with_eos=continuation.ended_with_eos,
        cap_hit=continuation.cap_hit,
        parsed_label=score.prediction,
        parse_passed=score.parse_passed,
        parse_reason=score.parse_reason,
        correct=score.correct,
        sampling_seed=continuation.sampling_seed,
        donor_example_id=fused.donor_example_id,
        sender_tokens=fused.sender_tokens,
        receiver_carrier_tokens=len(stream.carrier),
        terminal_tokens=len(stream.terminal),
        fused_prefix_length=fused.prefix_length,
    )


def _arm_run(batch: _Batch, arm_name: str) -> C2CArmRun:
    experiment, models = batch.experiment, batch.models
    arm = experiment.arm(arm_name)
    tokenizer = models.receiver_tokenizer
    streams = [
        receiver_streams(tokenizer, item, arm=arm, system_message=experiment.system_message)
        for item in batch.items
    ]
    donors = batch_donors(arm, experiment.donor_policy, batch.items)
    fused = fused_cache(
        experiment.relay(arm_name),
        fuser=models.fuser,
        receiver=batch.receiver,
        senders=batch.senders,
        donors=donors,
    )
    rows = _fusion_rows(fused, donors, batch.items)
    cache = dynamic_cache(fused.layers)
    # The cache keeps the only reference to the fused layers, freed as decoding grows it.
    del fused
    continuations = continue_terminal(
        models.receiver,
        tokenizer,
        cache=cache,
        carrier_lengths=batch.receiver.lengths,
        terminal=right_padded(
            [stream.terminal for stream in streams],
            pad_token_id=tokenizer.pad_token_id,
            first_position=batch.receiver.lengths,
        ),
        example_ids=[item.example_id for item in batch.items],
        seed=batch.seed,
        sampling=experiment.decoding.sampling,
        max_new_tokens=experiment.decoding.max_new_tokens,
    )
    examples = tuple(
        _example(batch.task, batch.index, item, stream=stream, continuation=continuation, fused=row)
        for item, stream, continuation, row in zip(
            batch.items, streams, continuations, rows, strict=True
        )
    )
    return C2CArmRun(arm=arm.name, examples=examples)


def run_batch(
    experiment: C2CExperimentSpec,
    models: Models,
    task: ReceiverNecessityTask,
    items: Sequence[ReceiverItem],
    *,
    batch_index: int,
    seed: int,
) -> tuple[C2CArmRun, ...]:
    """``seed`` is one of the experiment's receiver seeds."""
    order = experiment.arm_order[seed]
    system_message = experiment.system_message
    receiver = _carrier(
        models.receiver,
        models.receiver_tokenizer,
        [
            receiver_carrier(models.receiver_tokenizer, item, system_message=system_message)
            for item in items
        ],
    )
    relays = [experiment.relay(name) for name in order]
    sources = {relay.source for relay in relays if relay.transform != "zero"}
    senders = {
        source: _carrier(
            models.sender,
            models.sender_tokenizer,
            [
                sender_stream(
                    models.sender_tokenizer, item, source=source, system_message=system_message
                )
                for item in items
            ],
        )
        for source in sorted(sources)
    }
    batch = _Batch(
        experiment=experiment,
        models=models,
        task=task,
        items=items,
        index=batch_index,
        seed=seed,
        receiver=receiver,
        senders=senders,
    )
    return tuple(_arm_run(batch, name) for name in order)
