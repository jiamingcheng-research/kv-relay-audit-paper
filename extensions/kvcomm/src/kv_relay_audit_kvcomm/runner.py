"""One example of the KVComm experiment under one arm: sender prefill, communication and the
receiver's sampled answer.

The sender prefills its user turn alone. Every arm but ``zero`` hands the
communicator the sender cache, and the communicator keeps its selected layers
whole and every other layer's first row while the receiver prefills its own turn;
``zero`` hands it that selection with every key and value zeroed. Each example
seeds the global generator with its own per-instance seed before generating.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from kv_relay_audit.backbone.decoding import canonical_token_ids, generation_stop
from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.contracts.donors import batch_donors
from kv_relay_audit.contracts.experiment import PerInstanceDecoding
from kv_relay_audit.contracts.extensions import Relay, extension_relay
from kv_relay_audit.contracts.kvcomm import (
    KVCommIdentity,
    KVCommOutcome,
    KVCommReceiver,
    KVCommRecord,
    KVCommRunConfig,
)
from kv_relay_audit.seeds import receiver_sampling_seed
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem, ReceiverNecessityTask
from transformers import PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache

from kv_relay_audit_kvcomm.prompts import receiver_content, sender_content, user_turn_ids
from kv_relay_audit_kvcomm.upstream import CVCommunicator, QAPrompts


@dataclass(frozen=True)
class Communicator:
    """KVComm's communicator over the sender and receiver copies, with what prompts them."""

    upstream: CVCommunicator
    tokenizer: PreTrainedTokenizerBase
    prompts: QAPrompts


def _layers(cache: DynamicCache) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple(cache.to_legacy_cache())


def zeroed(cache: DynamicCache) -> DynamicCache:
    result = DynamicCache()
    for index, (key, value) in enumerate(_layers(cache)):
        result.update(torch.zeros_like(key), torch.zeros_like(value), index)
    return result


def _generated_token_ids(
    sequence: torch.Tensor, *, prompt_length: int, eos_token_id: int
) -> tuple[int, ...]:
    """KVComm generates one example at a time, so only EOS ends its continuation."""
    return canonical_token_ids(sequence[prompt_length:], eos_token_ids=(eos_token_id,))


@dataclass(frozen=True)
class _Relayed:
    cache: DynamicCache
    """What the communicator is handed."""
    communicated: DynamicCache
    """The communicator's selection, as the record measures it."""


def _relayed(upstream: CVCommunicator, sender_ids: list[int], relay: Relay) -> _Relayed:
    with torch.inference_mode():
        sender_cache = upstream.A(
            input_ids=torch.tensor([sender_ids], device=upstream.device),
            use_cache=True,
            return_dict=True,
        ).past_key_values
        communicated = upstream.prepare_key_cache(sender_cache)
        if relay.transform == "zero":
            communicated = zeroed(communicated)
            return _Relayed(cache=communicated, communicated=communicated)
    return _Relayed(cache=sender_cache, communicated=communicated)


def _generate(
    upstream: CVCommunicator,
    receiver_ids: list[int],
    relayed: DynamicCache,
    *,
    eos_token_id: int,
    decoding: PerInstanceDecoding,
    sampling_seed: int,
) -> tuple[int, ...]:
    receiver = torch.tensor([receiver_ids], device=upstream.device)
    torch.manual_seed(sampling_seed)
    with torch.inference_mode():
        generated = upstream.generate(
            receiver,
            attention_mask=torch.ones_like(receiver),
            out_A_past_key_values=relayed,
            max_new_tokens=decoding.max_new_tokens,
            temperature=decoding.sampling.temperature,
            top_p=decoding.sampling.top_p,
            do_sample=True,
            pad_token_id=eos_token_id,
            eos_token_id=eos_token_id,
            return_dict_in_generate=True,
        )
    return _generated_token_ids(
        generated.sequences[0], prompt_length=len(receiver_ids), eos_token_id=eos_token_id
    )


def run_example(
    communicator: Communicator,
    *,
    config: KVCommRunConfig,
    arm: Arm,
    seed: int,
    task: ReceiverNecessityTask,
    item: ReceiverItem,
    donor: ReceiverItem | None,
    batch_index: int,
) -> KVCommRecord:
    """``donor`` is the example whose text a deranged arm's sender prefills."""
    experiment = config.experiment
    tokenizer, prompts = communicator.tokenizer, communicator.prompts
    relay = extension_relay(arm)
    source = item if donor is None else donor
    sender_ids = user_turn_ids(
        tokenizer, sender_content(prompts, source.private_text(relay.source))
    )
    receiver_ids = user_turn_ids(tokenizer, receiver_content(prompts, item, arm=arm))
    relayed = _relayed(communicator.upstream, sender_ids, relay)
    sampling_seed = receiver_sampling_seed(seed, item.example_id)
    eos_token_id = tokenizer.eos_token_id
    token_ids = _generate(
        communicator.upstream,
        receiver_ids,
        relayed.cache,
        eos_token_id=eos_token_id,
        decoding=experiment.decoding,
        sampling_seed=sampling_seed,
    )
    stop = generation_stop(
        token_ids,
        eos_token_ids=(eos_token_id,),
        max_new_tokens=experiment.decoding.max_new_tokens,
    )
    text = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
    score = task.score(text, item, cap_hit=stop.cap_hit)
    return KVCommRecord(
        identity=KVCommIdentity(
            benchmark=experiment.task.name,
            model=experiment.model.model,
            split=experiment.task.split,
            seed=seed,
            example_id=item.example_id,
            config=config,
        ),
        receiver=KVCommReceiver(
            arm=arm.name,
            cache_source=relay.source,
            source_example_id=source.example_id,
            sampling_seed=sampling_seed,
            batch_index=batch_index,
            sender_prompt_tokens=len(sender_ids),
            receiver_prompt_tokens=len(receiver_ids),
            communicated_lengths=tuple(key.shape[-2] for key, _ in _layers(relayed.communicated)),
        ),
        outcome=KVCommOutcome(
            raw_output=text,
            generated_token_ids=token_ids,
            parsed_label=score.prediction,
            parse_passed=score.parse_passed,
            parse_reason=score.parse_reason,
            correct=score.correct,
            generation_cap_hit=stop.cap_hit,
            eos_reached=stop.eos_reached,
        ),
        test_data_accessed=experiment.test_data_accessed,
    )


def run_arm(
    communicator: Communicator,
    *,
    config: KVCommRunConfig,
    arm: Arm,
    seed: int,
    task: ReceiverNecessityTask,
    batches: Sequence[Sequence[ReceiverItem]],
    write: Callable[[KVCommRecord], None],
) -> None:
    """Every example of ``batches`` in order; a deranged arm's donors come from the experiment's
    donor policy."""
    for batch_index, items in enumerate(batches):
        donors = batch_donors(arm, config.experiment.donor_policy, items)
        for row, item in enumerate(items):
            write(
                run_example(
                    communicator,
                    config=config,
                    arm=arm,
                    seed=seed,
                    task=task,
                    item=item,
                    donor=None if donors is None else items[donors.sources[row]],
                    batch_index=batch_index,
                )
            )
