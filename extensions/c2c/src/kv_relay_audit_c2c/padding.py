"""Token rows padded into one batch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Padded:
    """Right-padded rows; padding is masked out and sits at position 0."""

    input_ids: tuple[tuple[int, ...], ...]
    attention_mask: tuple[tuple[int, ...], ...]
    position_ids: tuple[tuple[int, ...], ...]
    lengths: tuple[int, ...]


def right_padding_mask(lengths: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Each row's tokens unmasked, then masked padding up to the longest row."""
    width = max(lengths)
    return tuple((1,) * length + (0,) * (width - length) for length in lengths)


def right_padded(
    rows: Sequence[Sequence[int]], *, pad_token_id: int, first_position: Sequence[int] | None = None
) -> Padded:
    """``rows`` padded to the longest; row ``i``'s positions start at ``first_position[i]``."""
    lengths = tuple(len(row) for row in rows)
    if not rows or min(lengths) == 0:
        raise ValueError("every padded row needs at least one token")
    width = max(lengths)
    starts = first_position or (0,) * len(rows)
    return Padded(
        input_ids=tuple(tuple(row) + (pad_token_id,) * (width - len(row)) for row in rows),
        attention_mask=right_padding_mask(lengths),
        position_ids=tuple(
            tuple(range(start, start + length)) + (0,) * (width - length)
            for start, length in zip(starts, lengths, strict=True)
        ),
        lengths=lengths,
    )
