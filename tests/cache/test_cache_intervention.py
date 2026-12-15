from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from transformers.cache_utils import DynamicCache

from kv_relay_audit.cache.state import KVCacheState, KVPairs, truncate_cache_state
from kv_relay_audit.cache.transform import (
    RelayedCache,
    apply_cache_transform,
    cache_transform_events,
    check_cache_transform,
    transform_relayed_cache,
)
from kv_relay_audit.contracts.arms import CacheTransform
from kv_relay_audit.contracts.donors import DonorAssignment, cyclic_donors
from kv_relay_audit.contracts.events import CACHE_TRANSFORM_EVENT_SCHEMA
from tests.oracles.paper_run_intervention import intervene_as_paper_runs
from tests.support.states import relay_state

LAYOUTS = (
    {"prompt_lengths": [[3, 5, 4, 5]], "latent_steps": 0},
    {"prompt_lengths": [[3, 5, 4, 5], [6, 2, 6, 4], [1, 4, 3, 2]], "latent_steps": 3},
    {"prompt_lengths": [[7, 7, 2], [5, 1, 5]], "latent_steps": 4},
)
DTYPES = (torch.float32, torch.bfloat16)


def _assert_states_equal(
    state: KVCacheState,
    pairs: KVPairs,
    attention_mask: torch.Tensor,
    next_position_ids: torch.Tensor,
) -> None:
    actual_pairs = state.kv_pairs()
    assert len(actual_pairs) == len(pairs)
    for actual, expected in zip(actual_pairs, pairs, strict=True):
        for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
            assert actual_tensor.dtype == expected_tensor.dtype
            assert torch.equal(actual_tensor, expected_tensor)
    assert attention_mask.dtype == state.attention_mask.dtype
    assert torch.equal(state.attention_mask, attention_mask)
    assert torch.equal(state.next_position_ids, next_position_ids)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("transform", ["true", "zero", "random"])
def test_paper_presets_match_paper_run_intervention(
    layout: dict, dtype: torch.dtype, transform: CacheTransform
) -> None:
    state = relay_state(**layout, dtype=dtype, seed=11)
    result = apply_cache_transform(
        state, transform, random_seed=53 if transform == "random" else None
    )
    _assert_states_equal(
        result,
        *intervene_as_paper_runs(
            state.kv_pairs(),
            state.attention_mask,
            state.next_position_ids,
            intervention=transform,
            random_seed=53,
        ),
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("explicit", [False, True])
def test_paper_deranged_preset_matches_paper_run_intervention(
    layout: dict, dtype: torch.dtype, explicit: bool
) -> None:
    state = relay_state(**layout, dtype=dtype, seed=17)
    if explicit:
        batch_size = state.batch_size
        donors = DonorAssignment(
            sources=tuple((row + batch_size - 1) % batch_size for row in range(batch_size))
        )
    else:
        donors = cyclic_donors(state.batch_size)
    result = apply_cache_transform(state, "deranged", donors=donors)
    _assert_states_equal(
        result,
        *intervene_as_paper_runs(
            state.kv_pairs(),
            state.attention_mask,
            state.next_position_ids,
            intervention="deranged",
            random_seed=0,
            source_indices=donors.sources if explicit else None,
        ),
    )


def test_true_preset_hands_back_the_relayed_state() -> None:
    state = relay_state(prompt_lengths=[[2, 3]], latent_steps=2)
    assert apply_cache_transform(state, "true") is state


@pytest.mark.parametrize("transform", ["true", "zero", "deranged", "random"])
def test_paper_preset_events_pass(transform: CacheTransform) -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4, 5], [6, 2, 6, 4]], latent_steps=2, seed=1)
    donors = cyclic_donors(state.batch_size) if transform == "deranged" else None
    result = transform_relayed_cache(
        RelayedCache(state, transform, batch_index=0, intervention_seed=42, donors=donors),
        list("wxyz"),
    )
    events = result.events
    expected_sources = list("xyzw") if transform == "deranged" else list("wxyz")
    assert [event.steps[0].source_example_id for event in events] == expected_sources
    for event in events:
        assert event.schema_version == CACHE_TRANSFORM_EVENT_SCHEMA
        (step,) = event.steps
        assert step.origins == ("generated", "prompt")
        assert step.rows == ((0, state.physical_length),)
        assert event.position_source_row_index == step.source_row_index


def test_the_intervention_rejects_a_cache_the_transform_did_not_produce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4]], latent_steps=2, seed=1)
    donors = cyclic_donors(state.batch_size)
    deranged = apply_cache_transform(state, "deranged", donors=donors)
    zeroed_kv = apply_cache_transform(state, "zero").past_key_values
    bad = KVCacheState(zeroed_kv, deranged.attention_mask, deranged.next_position_ids)
    monkeypatch.setattr(
        "kv_relay_audit.cache.transform.apply_cache_transform", lambda *_, **__: bad
    )
    with pytest.raises(ValueError, match="row 0: K/V rows .* not the deranged transform of row 1"):
        transform_relayed_cache(
            RelayedCache(state, "deranged", batch_index=0, intervention_seed=0, donors=donors),
            ["a", "b", "c"],
        )


def test_deranged_transform_needs_donors_of_the_batch_size() -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4]], latent_steps=1)
    with pytest.raises(ValueError, match="needs a donor assignment"):
        apply_cache_transform(state, "deranged")
    with pytest.raises(ValueError, match="covers 2 examples"):
        apply_cache_transform(state, "deranged", donors=cyclic_donors(2))


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_random_evidence_checks_the_matched_moments(dtype: torch.dtype) -> None:
    state = relay_state(
        prompt_lengths=[[60, 41, 57], [33, 64, 12]],
        latent_steps=40,
        heads=8,
        head_dim=64,
        dtype=dtype,
        seed=2,
    )
    result = apply_cache_transform(state, "random", random_seed=42)
    check_cache_transform(state, result, transform="random")

    shifted = _map_kv(result, lambda tensor: tensor + 4 * tensor.float().std().to(tensor.dtype))
    with pytest.raises(ValueError, match="not the random transform"):
        check_cache_transform(state, shifted, transform="random")
    scaled = _map_kv(result, lambda tensor: (tensor - tensor.mean()) * 2 + tensor.mean())
    with pytest.raises(ValueError, match="not the random transform"):
        check_cache_transform(state, scaled, transform="random")


def _map_kv(state: KVCacheState, change: Callable[[torch.Tensor], torch.Tensor]) -> KVCacheState:
    """``state`` with ``change`` applied to every example's K and V separately."""

    def per_example(tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack([change(row) for row in tensor])

    return KVCacheState(
        DynamicCache(
            tuple((per_example(keys), per_example(values)) for keys, values in state.kv_pairs())
        ),
        state.attention_mask,
        state.next_position_ids,
    )


@pytest.mark.parametrize(
    ("transform", "random_seed", "donors", "message"),
    [
        ("zero", None, cyclic_donors(3), "zero transform takes no donor assignment"),
        ("true", 0, None, "true transform takes no random_seed"),
        ("deranged", 0, cyclic_donors(3), "deranged transform takes no random_seed"),
        ("random", None, None, "random transform needs a random_seed"),
    ],
)
def test_a_transform_refuses_inputs_it_does_not_use_and_needs_its_own(
    transform: CacheTransform, random_seed: int | None, donors: DonorAssignment | None, message: str
) -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4]], latent_steps=1)
    with pytest.raises(ValueError, match=message):
        apply_cache_transform(state, transform, random_seed=random_seed, donors=donors)


def _replace_row(tensor: torch.Tensor, row: int, value: torch.Tensor) -> torch.Tensor:
    replaced = tensor.clone()
    replaced[row] = value
    return replaced


def test_the_check_rejects_a_zero_cache_with_a_nonzero_row() -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4]], latent_steps=1, seed=1)
    zeroed = apply_cache_transform(state, "zero")
    (keys, values), *rest = zeroed.kv_pairs()
    tampered = KVCacheState(
        DynamicCache(((_replace_row(keys, 2, keys[2] + 1), values), *rest)),
        zeroed.attention_mask,
        zeroed.next_position_ids,
    )
    with pytest.raises(ValueError, match="row 2: K/V rows .* not the zero transform of row 2"):
        check_cache_transform(state, tampered, transform="zero")


def test_the_check_rejects_a_mask_or_position_from_another_row() -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4]], latent_steps=1, seed=1)
    wrong_mask = KVCacheState(
        state.past_key_values,
        _replace_row(state.attention_mask, 0, state.attention_mask[1]),
        state.next_position_ids,
    )
    with pytest.raises(ValueError, match="row 0: mask is not the mask of row 0"):
        check_cache_transform(state, wrong_mask, transform="true")
    wrong_position = KVCacheState(
        state.past_key_values,
        state.attention_mask,
        _replace_row(state.next_position_ids, 1, state.next_position_ids[1] + 1),
    )
    with pytest.raises(ValueError, match="row 1: next position is not the one of row 1"):
        check_cache_transform(state, wrong_position, transform="true")


def test_the_check_rejects_a_changed_layout() -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4]], latent_steps=2, seed=1)
    with pytest.raises(ValueError, match="changed the K/V shapes"):
        check_cache_transform(state, truncate_cache_state(state, 2), transform="true")
    with pytest.raises(ValueError, match="changed the batch size"):
        check_cache_transform(
            state, relay_state(prompt_lengths=[[3, 5]], latent_steps=2), transform="true"
        )


def test_events_cover_the_whole_batch() -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4]], latent_steps=1)
    with pytest.raises(ValueError, match="complete batch"):
        cache_transform_events(state, state, transform="true", example_ids=["a"], batch_index=0)


def test_an_empty_batch_transforms_to_an_empty_batch() -> None:
    keys = torch.zeros(0, 2, 0, 4)
    state = KVCacheState(
        DynamicCache(((keys, keys.clone()),)),
        torch.zeros(0, 0, dtype=torch.long),
        torch.zeros(0, dtype=torch.long),
    )
    zeroed = apply_cache_transform(state, "zero")
    assert zeroed.batch_size == 0
    assert zeroed.kv_pairs()[0][0].shape == (0, 2, 0, 4)


def test_the_relayed_random_seed_is_the_intervention_seed_plus_the_batch_index() -> None:
    state = relay_state(prompt_lengths=[[3, 5, 4]], latent_steps=2, seed=1)
    relayed = RelayedCache(state, "random", batch_index=3, intervention_seed=42, donors=None)
    result = transform_relayed_cache(relayed, ["a", "b", "c"]).state
    expected = apply_cache_transform(state, "random", random_seed=45)
    _assert_states_equal(
        result, expected.kv_pairs(), expected.attention_mask, expected.next_position_ids
    )
