"""Small random relay caches laid out like the native four-role relay."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from transformers.cache_utils import DynamicCache

from kv_relay_audit.cache.state import KVCacheState


def relay_state(
    *,
    prompt_lengths: Sequence[Sequence[int]],
    latent_steps: int,
    layers: int = 2,
    heads: int = 2,
    head_dim: int = 4,
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> KVCacheState:
    """One left-padded prompt block plus ``latent_steps`` generated rows per sender role.

    ``prompt_lengths[r][i]`` is the unpadded prompt length of example ``i`` for role ``r``.
    """
    batch_size = len(prompt_lengths[0])
    masks = []
    for lengths in prompt_lengths:
        width = max(lengths)
        masks.append(torch.tensor([[0] * (width - length) + [1] * length for length in lengths]))
        if latent_steps:
            masks.append(torch.ones(batch_size, latent_steps, dtype=torch.long))
    attention_mask = torch.cat(masks, dim=1)
    generator = torch.Generator().manual_seed(seed)
    shape = (batch_size, heads, attention_mask.shape[1], head_dim)
    pairs = tuple(
        (
            torch.randn(shape, generator=generator).to(dtype),
            torch.randn(shape, generator=generator).to(dtype),
        )
        for _ in range(layers)
    )
    return KVCacheState(
        past_key_values=DynamicCache(pairs),
        attention_mask=attention_mask,
        next_position_ids=attention_mask.sum(dim=-1),
    )
