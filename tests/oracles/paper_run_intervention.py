"""The cache intervention the paper's reported experiments ran, kept as a test oracle.

A port of ``cache_intervention.intervene_cache_state`` from the archived code
the reported experiments ran: same operations in the same order, on raw tensors
instead of a cache-state object.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

Pairs = tuple[tuple[torch.Tensor, torch.Tensor], ...]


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
    standardized = (noise - noise_mean) / noise_std.clamp_min(torch.finfo(noise.dtype).eps)
    matched = standardized * source_std + source_mean
    return matched.to(dtype=tensor.dtype)


def intervene_as_paper_runs(
    pairs: Pairs,
    attention_mask: torch.Tensor,
    next_position_ids: torch.Tensor,
    *,
    intervention: str,
    random_seed: int,
    source_indices: Sequence[int] | None = None,
) -> tuple[Pairs, torch.Tensor, torch.Tensor]:
    if intervention == "true":
        return pairs, attention_mask, next_position_ids
    if intervention == "zero":
        return (
            tuple((torch.zeros_like(keys), torch.zeros_like(values)) for keys, values in pairs),
            attention_mask.detach().clone(),
            next_position_ids.detach().clone(),
        )
    if intervention == "deranged":
        batch_size = attention_mask.shape[0]
        if source_indices is None:
            sources = torch.roll(torch.arange(batch_size, device=attention_mask.device), shifts=-1)
        else:
            sources = torch.tensor(
                tuple(int(index) for index in source_indices),
                dtype=torch.long,
                device=attention_mask.device,
            )
        return (
            tuple(
                (
                    keys.index_select(0, sources.to(keys.device)),
                    values.index_select(0, sources.to(values.device)),
                )
                for keys, values in pairs
            ),
            attention_mask.index_select(0, sources),
            next_position_ids.index_select(0, sources),
        )
    if intervention != "random":
        raise ValueError(f"unknown cache intervention: {intervention}")
    generator = torch.Generator(device=pairs[0][0].device)
    generator.manual_seed(random_seed)
    return (
        tuple(
            (
                _moment_matched_random(keys, generator=generator),
                _moment_matched_random(values, generator=generator),
            )
            for keys, values in pairs
        ),
        attention_mask.detach().clone(),
        next_position_ids.detach().clone(),
    )
