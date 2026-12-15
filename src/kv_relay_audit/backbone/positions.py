"""Semantic positions and attention masks for left-padded blocks appended to a cache.

Positions count only active (unmasked) rows, so padding never shifts an
example's rotary frame. Per example, ``start_position_ids`` is the position of
a block's first active row, and ``next_position_ids`` the position the next
appended row takes; a block appended to a cache starts at the cache's next
position. ``semantic_position_offset`` is that next position minus the active
rows the cache still holds: the start to count from over the whole mask.
"""

from __future__ import annotations

import torch


def semantic_position_ids(
    attention_mask: torch.Tensor, start_position_ids: torch.Tensor
) -> torch.Tensor:
    """Per-example positions of a block that starts at ``start_position_ids``; padding gets 1."""
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, query_rows]")
    if start_position_ids.shape != (attention_mask.shape[0],):
        raise ValueError("start_position_ids must have shape [batch]")
    positions = attention_mask.long().cumsum(dim=-1) - 1
    positions = positions + start_position_ids[:, None]
    positions.masked_fill_(attention_mask == 0, 1)
    return positions


def active_rows(attention_mask: torch.Tensor) -> tuple[int, ...]:
    """Each example's active rows."""
    return tuple(int(rows) for rows in attention_mask.sum(dim=-1).tolist())


def advance_position_ids(
    start_position_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """The next position after a block: the start plus the block's active rows."""
    return start_position_ids + attention_mask.long().sum(dim=-1)


def append_attention_mask(
    historical_mask: torch.Tensor | None, current_mask: torch.Tensor
) -> torch.Tensor:
    if historical_mask is None:
        return current_mask.detach().clone()
    return torch.cat([historical_mask, current_mask], dim=-1)


def gather_last_active(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Each example's hidden state at its last active row, ``[batch, hidden]``."""
    active = attention_mask.bool()
    if not bool(active.any(dim=-1).all().item()):
        raise ValueError("every row must contain at least one active token")
    physical_indices = torch.arange(
        attention_mask.shape[1], dtype=torch.long, device=attention_mask.device
    ).expand_as(attention_mask)
    last_active = physical_indices.masked_fill(~active, -1).max(dim=-1).values
    batch_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    return hidden_states[batch_indices, last_active]
