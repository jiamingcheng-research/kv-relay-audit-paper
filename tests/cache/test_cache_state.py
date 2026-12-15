from __future__ import annotations

import pytest
import torch
from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer

from kv_relay_audit.cache.state import KVCacheState, full_dynamic_cache, truncate_cache_state
from tests.support.states import relay_state


def test_truncation_keeps_the_newest_rows() -> None:
    state = relay_state(prompt_lengths=[[3, 4], [2, 5]], latent_steps=3)
    assert truncate_cache_state(state, 3).physical_length == 3
    clipped = truncate_cache_state(state, 6)
    assert torch.equal(clipped.attention_mask, state.attention_mask[:, 9:])
    assert torch.equal(clipped.next_position_ids, state.next_position_ids)
    for (keys, values), (clipped_keys, clipped_values) in zip(
        state.kv_pairs(), clipped.kv_pairs(), strict=True
    ):
        assert torch.equal(clipped_keys, keys[..., 9:, :])
        assert torch.equal(clipped_values, values[..., 9:, :])


def test_truncation_edges() -> None:
    state = relay_state(prompt_lengths=[[3, 4]], latent_steps=2)
    with pytest.raises(ValueError, match="at least one cache row"):
        truncate_cache_state(state, 0)
    assert truncate_cache_state(state, 50) is state


def test_an_appendable_cache_takes_appends_without_changing_the_state() -> None:
    state = relay_state(prompt_lengths=[[3, 4]], latent_steps=2)
    before = state.kv_pairs()
    cloned = state.appendable_cache()
    keys, values = before[0]
    cloned.update(torch.ones_like(keys[..., :1, :]), torch.ones_like(values[..., :1, :]), 0)
    assert cloned.get_seq_length() == state.physical_length + 1
    assert state.past_key_values.get_seq_length() == state.physical_length
    for (original_keys, original_values), (kept_keys, kept_values) in zip(
        before, state.kv_pairs(), strict=True
    ):
        assert kept_keys is original_keys
        assert kept_values is original_values


def test_only_a_full_initialized_dynamic_cache_is_accepted() -> None:
    pairs = relay_state(prompt_lengths=[[3, 4]], latent_steps=1).kv_pairs()

    class Subclass(DynamicCache):
        pass

    with pytest.raises(TypeError, match="expected DynamicCache"):
        full_dynamic_cache(Subclass(pairs))
    sliding = DynamicCache(pairs)
    sliding_layer = DynamicSlidingWindowLayer(sliding_window=8)
    sliding_layer.update(*pairs[0])
    assert sliding_layer.is_initialized
    sliding.layers[0] = sliding_layer
    with pytest.raises(TypeError, match="DynamicSlidingWindowLayer"):
        full_dynamic_cache(sliding)
    with pytest.raises(ValueError, match="initialized layers"):
        full_dynamic_cache(DynamicCache())
    offloaded = DynamicCache(pairs)
    offloaded.offloading = True
    with pytest.raises(ValueError, match="offloaded"):
        full_dynamic_cache(offloaded)
    assert isinstance(full_dynamic_cache(DynamicCache(pairs)), DynamicCache)


def test_a_state_needs_a_binary_mask_as_wide_as_the_cache() -> None:
    state = relay_state(prompt_lengths=[[3, 4]], latent_steps=1)
    with pytest.raises(ValueError, match="attention-mask width"):
        KVCacheState(state.past_key_values, state.attention_mask[:, 1:], state.next_position_ids)
    with pytest.raises(ValueError, match="0 or 1"):
        KVCacheState(state.past_key_values, state.attention_mask * 2, state.next_position_ids)
