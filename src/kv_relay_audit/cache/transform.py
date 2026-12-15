"""Whole-cache transforms at the receiver boundary: apply one, check it, record it.

A derangement moves each donor's K/V, attention mask and semantic positions together.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import torch
from transformers.cache_utils import DynamicCache

from kv_relay_audit.cache.state import KVCacheState, KVPairs
from kv_relay_audit.contracts.arms import CacheTransform, requires_donors
from kv_relay_audit.contracts.donors import DonorAssignment
from kv_relay_audit.contracts.events import (
    CACHE_ORIGINS,
    CACHE_TRANSFORM_RULES,
    FIRST_CACHE_ROW,
    CacheTransformEvent,
    LayerKVShape,
    StepEvent,
)
from kv_relay_audit.seeds import cache_transform_seed


def _donor_sources(
    state: KVCacheState, transform: CacheTransform, donors: DonorAssignment | None
) -> tuple[int, ...]:
    """Per row, the row whose cache it receives."""
    if not requires_donors(transform):
        if donors is not None:
            raise ValueError(f"the {transform} transform takes no donor assignment")
        return tuple(range(state.batch_size))
    if donors is None:
        raise ValueError(f"the {transform} transform needs a donor assignment")
    if donors.batch_size != state.batch_size:
        raise ValueError(
            f"donor assignment covers {donors.batch_size} examples, cache has {state.batch_size}"
        )
    return donors.sources


def _moment_matched_random(tensor: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor:
    source = tensor.to(dtype=torch.float32)
    feature_dims = tuple(range(1, source.ndim))
    source_mean = source.mean(dim=feature_dims, keepdim=True)
    source_std = source.std(dim=feature_dims, correction=0, keepdim=True)
    noise = torch.randn(
        source.shape, dtype=torch.float32, device=source.device, generator=generator
    )
    noise_mean = noise.mean(dim=feature_dims, keepdim=True)
    noise_std = noise.std(dim=feature_dims, correction=0, keepdim=True)
    matched = noise.sub_(noise_mean).div_(noise_std.clamp_min(torch.finfo(noise.dtype).eps))
    return matched.mul_(source_std).add_(source_mean).to(dtype=tensor.dtype)


def apply_cache_transform(
    state: KVCacheState,
    transform: CacheTransform,
    *,
    random_seed: int | None = None,
    donors: DonorAssignment | None = None,
) -> KVCacheState:
    """Apply ``transform`` to the receiver cache without modifying the input state.

    ``random_seed`` seeds the random transform and ``donors`` assigns the deranged
    one; each is given exactly for its transform.
    """
    if random_seed is not None and transform != "random":
        raise ValueError(f"the {transform} transform takes no random_seed")
    sources = _donor_sources(state, transform, donors)
    if transform == "true":
        return state
    pairs = state.kv_pairs()
    source_rows = torch.tensor(sources, dtype=torch.long, device=state.attention_mask.device)

    def gather(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, source_rows.to(tensor.device))

    transform_tensor: Callable[[torch.Tensor], torch.Tensor]
    if transform == "deranged":
        transform_tensor = gather
    elif transform == "random":
        if random_seed is None:
            raise ValueError("the random transform needs a random_seed")
        generator = torch.Generator(device=pairs[0][0].device).manual_seed(random_seed)
        transform_tensor = partial(_moment_matched_random, generator=generator)
    else:
        transform_tensor = torch.zeros_like
    transformed = tuple(
        (transform_tensor(keys), transform_tensor(values)) for keys, values in pairs
    )
    return KVCacheState(
        DynamicCache(transformed), gather(state.attention_mask), gather(state.next_position_ids)
    )


def _moments_match(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    """Whether ``actual`` has the mean and population std of ``expected``.

    The tolerance bounds rounding to the cache dtype plus float32 reduction
    error, both relative to the root mean square of ``expected``.
    """
    relative_tolerance = torch.finfo(actual.dtype).eps + 64 * torch.finfo(torch.float32).eps
    actual = actual.to(torch.float64)
    expected = expected.to(torch.float64)
    tolerance = relative_tolerance * expected.square().mean().sqrt()
    return bool(
        (actual.mean() - expected.mean()).abs() <= tolerance
        and (actual.std(correction=0) - expected.std(correction=0)).abs() <= tolerance
    )


def _example_kv_shapes(pairs: KVPairs) -> tuple[LayerKVShape, ...]:
    return tuple(
        LayerKVShape(key=tuple(keys.shape[1:]), value=tuple(values.shape[1:]))
        for keys, values in pairs
    )


def _row_matches(
    before: KVPairs, after: KVPairs, *, row: int, source: int, transform: CacheTransform
) -> bool:
    check = _moments_match if transform == "random" else torch.equal
    return all(
        check(after_tensor[row], before_tensor[source])
        for before_layer, after_layer in zip(before, after, strict=True)
        for before_tensor, after_tensor in zip(before_layer, after_layer, strict=True)
    )


def _kv_nonzero_counts(state: KVCacheState) -> tuple[int, ...]:
    """Per example, the nonzero K/V elements across every layer."""
    counts = torch.zeros(state.batch_size, dtype=torch.long, device=state.attention_mask.device)
    for pair in state.kv_pairs():
        for tensor in pair:
            counts += torch.count_nonzero(tensor.flatten(start_dim=1), dim=1).to(counts.device)
    return tuple(counts.tolist())


def check_cache_transform(
    before: KVCacheState,
    after: KVCacheState,
    *,
    transform: CacheTransform,
    donors: DonorAssignment | None = None,
) -> None:
    """Raise unless ``after`` is ``transform`` applied to ``before``, row by row.

    Zero must leave no nonzero element, random must match each source row's
    moments, and the other transforms must copy the source row exactly; the
    mask and next position always come from the source row.
    """
    if before.batch_size != after.batch_size:
        raise ValueError("cache transform changed the batch size")
    before_pairs = before.kv_pairs()
    after_pairs = after.kv_pairs()
    if _example_kv_shapes(before_pairs) != _example_kv_shapes(after_pairs):
        raise ValueError("cache transform changed the K/V shapes")
    sources = _donor_sources(before, transform, donors)
    nonzero_counts = _kv_nonzero_counts(after) if transform == "zero" else None
    pre_positions = before.next_position_ids.tolist()
    post_positions = after.next_position_ids.tolist()
    for row, source in enumerate(sources):
        matches = (
            nonzero_counts[row] == 0
            if nonzero_counts is not None
            else _row_matches(
                before_pairs, after_pairs, row=row, source=source, transform=transform
            )
        )
        if not matches:
            raise ValueError(
                f"row {row}: K/V rows 0:{before.physical_length} are not the {transform} "
                f"transform of row {source}"
            )
        if not torch.equal(after.attention_mask[row], before.attention_mask[source]):
            raise ValueError(f"row {row}: mask is not the mask of row {source}")
        if post_positions[row] != pre_positions[source]:
            raise ValueError(f"row {row}: next position is not the one of row {source}")


def cache_transform_events(
    before: KVCacheState,
    after: KVCacheState,
    *,
    transform: CacheTransform,
    example_ids: Sequence[str],
    batch_index: int,
    donors: DonorAssignment | None = None,
) -> tuple[CacheTransformEvent, ...]:
    """Record ``transform`` on each example; ``check_cache_transform`` vouches for it."""
    if len(example_ids) != before.batch_size:
        raise ValueError("cache transform evidence must cover the complete batch")
    sources = _donor_sources(before, transform, donors)
    pre_shapes = _example_kv_shapes(before.kv_pairs())
    post_shapes = _example_kv_shapes(after.kv_pairs())
    nonzero_counts = _kv_nonzero_counts(after)
    pre_positions = before.next_position_ids.tolist()
    post_positions = after.next_position_ids.tolist()
    pre_mask_shape = tuple(before.attention_mask.shape[1:])
    post_mask_shape = tuple(after.attention_mask.shape[1:])
    return tuple(
        CacheTransformEvent(
            batch_index=batch_index,
            example_id=example_id,
            steps=(
                StepEvent(
                    origins=CACHE_ORIGINS,
                    rows=((FIRST_CACHE_ROW, before.physical_length),),
                    transform=transform,
                    rule=CACHE_TRANSFORM_RULES[transform],
                    source_row_index=source,
                    source_example_id=example_ids[source],
                ),
            ),
            pre_kv_shapes=pre_shapes,
            post_kv_shapes=post_shapes,
            pre_mask_shape=pre_mask_shape,
            post_mask_shape=post_mask_shape,
            pre_next_position_id=pre_positions[row],
            position_source_row_index=source,
            source_pre_next_position_id=pre_positions[source],
            post_next_position_id=post_positions[row],
            post_kv_nonzero_count=nonzero_counts[row],
        )
        for row, (example_id, source) in enumerate(zip(example_ids, sources, strict=True))
    )


@dataclass(frozen=True)
class RelayedCache:
    """The senders' cache of one batch, and the cache transform the receiver boundary applies."""

    state: KVCacheState
    transform: CacheTransform
    batch_index: int
    intervention_seed: int
    """The experiment's seed; the random transform derives its batch seed from it."""
    donors: DonorAssignment | None


@dataclass(frozen=True)
class TransformedCache:
    state: KVCacheState
    events: tuple[CacheTransformEvent, ...]


def transform_relayed_cache(relayed: RelayedCache, example_ids: Sequence[str]) -> TransformedCache:
    """Apply the relayed cache's transform, check the result and record it per example."""
    random_seed = (
        cache_transform_seed(relayed.intervention_seed, relayed.batch_index)
        if relayed.transform == "random"
        else None
    )
    transformed = apply_cache_transform(
        relayed.state, relayed.transform, random_seed=random_seed, donors=relayed.donors
    )
    check_cache_transform(
        relayed.state, transformed, transform=relayed.transform, donors=relayed.donors
    )
    events = cache_transform_events(
        relayed.state,
        transformed,
        transform=relayed.transform,
        example_ids=example_ids,
        batch_index=relayed.batch_index,
        donors=relayed.donors,
    )
    return TransformedCache(transformed, events)
