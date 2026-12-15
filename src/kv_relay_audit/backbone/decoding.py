# This file is a modified version of models.py from LatentMAS
# (https://github.com/Gen-Verse/LatentMAS, commit 9a9e4d33), Copyright the
# LatentMAS authors, licensed under the Apache License, Version 2.0.
# Changes: trim token IDs at EOS or padding and report whether generation
# stopped at its token limit.
"""Token handling shared by the relay and HLFR decoders."""

from __future__ import annotations

from collections.abc import Collection
from types import MappingProxyType
from typing import NamedTuple

import torch


def canonical_token_ids(
    generated_ids: torch.Tensor, *, eos_token_ids: Collection[int], pad_token_id: int | None = None
) -> tuple[int, ...]:
    """Generated ids up to and including the first EOS, without padding."""
    canonical: list[int] = []
    for token_id in generated_ids.tolist():
        if token_id in eos_token_ids:
            canonical.append(token_id)
            break
        if token_id == pad_token_id:
            break
        canonical.append(token_id)
    return tuple(canonical)


class GenerationStop(NamedTuple):
    eos_reached: bool
    cap_hit: bool


def generation_stop(
    token_ids: tuple[int, ...], *, eos_token_ids: Collection[int], max_new_tokens: int
) -> GenerationStop:
    """EOS takes precedence when it lands exactly at the token limit."""
    ended = bool(token_ids) and token_ids[-1] in eos_token_ids
    return GenerationStop(eos_reached=ended, cap_hit=len(token_ids) >= max_new_tokens and not ended)


GREEDY = MappingProxyType(
    {"do_sample": False, "num_beams": 1, "temperature": None, "top_p": None, "top_k": None}
)
