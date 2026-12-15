# This file is a modified version of methods/latent_mas.py and
# methods/__init__.py from LatentMAS (https://github.com/Gen-Verse/LatentMAS,
# commit 9a9e4d33), Copyright the LatentMAS authors, licensed under the Apache
# License, Version 2.0.
# Changes: the batch method is split into a sender pass that returns the
# relayed cache state and a receiver pass that applies the arm's cache transform
# at the receiver boundary before the judger decodes, or lets the judger
# decode alone when no cache is relayed; prompts come from a task protocol;
# the vLLM path is removed.
"""The native LatentMAS relay: planner, critic and refiner relay a KV cache to
the judger."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic

import torch

from kv_relay_audit.backbone.loading import Backbone
from kv_relay_audit.backbone.positions import active_rows
from kv_relay_audit.cache.state import KVCacheState, truncate_cache_state
from kv_relay_audit.cache.transform import RelayedCache, transform_relayed_cache
from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.contracts.events import CacheTransformEvent
from kv_relay_audit.contracts.experiment import Decoding, Interface
from kv_relay_audit.relay.generation import TextGeneration, generate_latent, generate_text
from kv_relay_audit.tasks.base import ItemT, Role, Score, Task

SENDER_ROLES: tuple[Role, ...] = ("planner", "critic", "refiner")
RECEIVER_ROLE = "judger"


@dataclass(frozen=True)
class RolePrompts:
    role: Role
    prompts: tuple[str, ...]


@dataclass(frozen=True)
class RelayContribution:
    """The rows one sender role added to the relayed cache, before any truncation."""

    role: Role
    prompt_rows: tuple[int, ...]
    """Per example, the active prompt rows; padding excluded."""
    latent_rows: int
    padded_rows_added: int
    cache_rows_after: int


@dataclass(frozen=True)
class SenderPass:
    state: KVCacheState
    prompts: tuple[RolePrompts, ...]
    contributions: tuple[RelayContribution, ...]


@dataclass(frozen=True)
class ReceiverResult:
    generation: TextGeneration
    score: Score
    cache_transform_event: CacheTransformEvent | None
    """None when no cache was relayed."""


@dataclass(frozen=True)
class ReceiverPass:
    prompts: RolePrompts
    results: tuple[ReceiverResult, ...]
    ttft_sec: float | None
    """The judger's time to first token; see ``TextBatch.ttft_sec``."""


@dataclass(frozen=True)
class LatentMASRelay(Generic[ItemT]):
    backbone: Backbone
    task: Task[ItemT]
    latent_steps: int
    latent_target_norm: torch.Tensor
    """The mean input-embedding norm each latent input is rescaled to."""
    interface: Interface
    decoding: Decoding

    def _encode_role(
        self, items: Sequence[ItemT], role: Role, arm: Arm
    ) -> tuple[RolePrompts, torch.Tensor, torch.Tensor]:
        prompts = [
            self.backbone.render_chat(self.task.messages(item, role=role, arm=arm))
            for item in items
        ]
        input_ids, attention_mask = self.backbone.encode(prompts)
        return RolePrompts(role, tuple(prompts)), input_ids, attention_mask

    def sender_pass(self, items: Sequence[ItemT], arm: Arm) -> SenderPass:
        """Run planner, critic and refiner; each prefills its prompt and appends latent rows."""
        state: KVCacheState | None = None
        prompts = []
        contributions = []
        for role in SENDER_ROLES:
            role_prompts, input_ids, attention_mask = self._encode_role(items, role, arm)
            previous_rows = 0 if state is None else state.physical_length
            state = generate_latent(
                self.backbone,
                input_ids,
                attention_mask,
                latent_steps=self.latent_steps,
                latent_target_norm=self.latent_target_norm,
                cache_state=state,
            )
            prompts.append(role_prompts)
            contributions.append(
                RelayContribution(
                    role=role,
                    prompt_rows=active_rows(attention_mask),
                    latent_rows=self.latent_steps,
                    padded_rows_added=state.physical_length - previous_rows,
                    cache_rows_after=state.physical_length,
                )
            )
            if self.interface == "latent_only":
                state = truncate_cache_state(state, self.latent_steps)
        if state is None:
            raise RuntimeError("the relay has no sender roles")
        return SenderPass(state=state, prompts=tuple(prompts), contributions=tuple(contributions))

    def receiver_pass(
        self,
        items: Sequence[ItemT],
        arm: Arm,
        relayed: RelayedCache | None,
        sampling_seeds: Sequence[int] | None,
    ) -> ReceiverPass:
        """Apply the cache transform to the relayed cache, if there is one, then let the judger
        decode and score."""
        cache_state: KVCacheState | None = None
        events: tuple[CacheTransformEvent | None, ...] = (None,) * len(items)
        if relayed is not None:
            transformed = transform_relayed_cache(relayed, [item.example_id for item in items])
            cache_state, events = transformed.state, transformed.events
        prompts, input_ids, attention_mask = self._encode_role(items, RECEIVER_ROLE, arm)
        batch = generate_text(
            self.backbone,
            input_ids,
            attention_mask,
            cache_state=cache_state,
            decoding=self.decoding,
            sampling_seeds=sampling_seeds,
        )
        results = tuple(
            ReceiverResult(
                generation=generation,
                score=self.task.score(generation.text, item, cap_hit=generation.cap_hit),
                cache_transform_event=event,
            )
            for item, generation, event in zip(items, batch.generations, events, strict=True)
        )
        return ReceiverPass(prompts=prompts, results=results, ttft_sec=batch.ttft_sec)
