"""The relayed KV cache plus the metadata Transformers does not keep."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

KVPairs = tuple[tuple[torch.Tensor, torch.Tensor], ...]


def _require_binary_attention_mask(attention_mask: torch.Tensor) -> None:
    if attention_mask.dtype.is_floating_point or attention_mask.dtype.is_complex:
        raise ValueError("attention_mask must use an integer or boolean dtype")
    if not bool(((attention_mask == 0) | (attention_mask == 1)).all().item()):
        raise ValueError("attention_mask elements must be 0 or 1")


def full_dynamic_cache(cache: object) -> DynamicCache:
    """``cache`` as the only kind the relay handles: an exact, initialized, on-device
    ``DynamicCache`` whose layers all keep every row."""
    if type(cache) is not DynamicCache:
        raise TypeError(f"expected DynamicCache, got {type(cache).__name__}")
    other_layers = sorted(
        {type(layer).__name__ for layer in cache.layers if type(layer) is not DynamicLayer}
    )
    if other_layers:
        raise TypeError(f"only full DynamicLayer caches are supported, got {other_layers}")
    if not cache.is_initialized:
        raise ValueError("cache must contain initialized layers")
    if cache.offloading:
        raise ValueError("offloaded caches are not supported")
    return cache


@dataclass(frozen=True)
class KVCacheState:
    """A cache, its attention mask and each example's next semantic position."""

    past_key_values: DynamicCache
    attention_mask: torch.Tensor
    next_position_ids: torch.Tensor

    def __post_init__(self) -> None:
        full_dynamic_cache(self.past_key_values)
        if self.attention_mask.ndim != 2:
            raise ValueError("attention_mask must have shape [batch, physical_rows]")
        if self.next_position_ids.ndim != 1:
            raise ValueError("next_position_ids must have shape [batch]")
        if self.attention_mask.shape[0] != self.next_position_ids.shape[0]:
            raise ValueError("cache mask and semantic positions must have the same batch size")
        if self.attention_mask.shape[1] != self.past_key_values.get_seq_length():
            raise ValueError("physical cache width must equal attention-mask width")
        _require_binary_attention_mask(self.attention_mask)
        if self.next_position_ids.dtype != torch.long:
            raise ValueError("next_position_ids must use torch.long")
        if self.attention_mask.device != self.next_position_ids.device:
            raise ValueError("cache mask and semantic positions must share a device")

    @property
    def batch_size(self) -> int:
        return int(self.attention_mask.shape[0])

    @property
    def physical_length(self) -> int:
        return int(self.attention_mask.shape[1])

    @property
    def semantic_position_offset(self) -> torch.Tensor:
        """Per example, the next position minus the active rows the cache still holds."""
        return self.next_position_ids - self.attention_mask.long().sum(dim=-1)

    def kv_pairs(self) -> KVPairs:
        """Each layer's keys and values, ``[batch, kv_heads, physical_rows, head_dim]``."""
        pairs = []
        for layer in self.past_key_values.layers:
            if layer.keys is None or layer.values is None:
                raise ValueError("cache must contain initialized layers")
            pairs.append((layer.keys, layer.values))
        return tuple(pairs)

    def appendable_cache(self) -> DynamicCache:
        """A copy of the cache the model can append to without touching this state.

        ``DynamicLayer.update`` concatenates into a new tensor and rebinds the
        layer's attributes, so copying the layer objects is enough; the tensors
        already stored are shared, never written.
        """
        cloned = copy.copy(self.past_key_values)
        cloned.layers = [copy.copy(layer) for layer in self.past_key_values.layers]
        return cloned


def truncate_cache_state(state: KVCacheState, tokens_to_keep: int) -> KVCacheState:
    """Keep the newest ``tokens_to_keep`` physical rows while preserving semantic next positions."""
    if tokens_to_keep <= 0:
        raise ValueError("truncation must keep at least one cache row")
    if tokens_to_keep >= state.physical_length:
        return state

    start = state.physical_length - tokens_to_keep
    # DynamicCache copies each tensor it is built from, so the slices need no clone.
    return KVCacheState(
        past_key_values=DynamicCache(
            (keys[..., start:, :], values[..., start:, :]) for keys, values in state.kv_pairs()
        ),
        attention_mask=state.attention_mask[:, start:].detach().clone(),
        next_position_ids=state.next_position_ids.detach().clone(),
    )
