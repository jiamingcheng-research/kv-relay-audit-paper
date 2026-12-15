"""The receiver cache an arm leaves for the terminal turn.

The arm's cache transform decides what is fused: ``true`` fuses the sender cache of
the arm's sender source as it is, ``deranged`` gives each example its donor's rows
first, and ``zero`` fuses nothing, so the receiver keeps its own carrier cache.
Per receiver layer, the projector rewrites the prefix both carriers cover, in the
projector's dtype; the receiver's rows past it stay as they are.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from kv_relay_audit.contracts.arms import SenderSource
from kv_relay_audit.contracts.donors import DonorAssignment
from kv_relay_audit.contracts.extensions import Relay

from kv_relay_audit_c2c.upstream import Fuser

Layer = tuple[torch.Tensor, torch.Tensor]
"""One layer's key and value, ``(batch, heads, rows, head_dim)``."""


@dataclass(frozen=True)
class Carrier:
    """A batch's prefilled carrier cache and each row's unpadded length."""

    layers: tuple[Layer, ...]
    lengths: tuple[int, ...]

    def rows(self, sources: tuple[int, ...]) -> Carrier:
        index = torch.tensor(sources, dtype=torch.long, device=self.layers[0][0].device)
        return Carrier(
            layers=tuple(
                (key.index_select(0, index), value.index_select(0, index))
                for key, value in self.layers
            ),
            lengths=tuple(self.lengths[source] for source in sources),
        )


@dataclass(frozen=True)
class FusedCache:
    layers: tuple[Layer, ...]
    prefix_lengths: tuple[int, ...]
    """Receiver rows the projectors rewrote, per example: 0 when nothing is fused."""
    sender_lengths: tuple[int, ...] | None
    """The lengths of the sender rows fused, in batch order; None when nothing is fused."""


def _prefix(layer: Layer, rows: torch.Tensor, length: int, dtype: torch.dtype) -> Layer:
    key, value = layer
    return (
        key.index_select(0, rows)[:, :, :length].to(dtype),
        value.index_select(0, rows)[:, :, :length].to(dtype),
    )


def _fused_layer(
    projector: torch.nn.Module,
    *,
    sender: Layer,
    receiver: Layer,
    prefix_lengths: tuple[int, ...],
    dtype: torch.dtype,
) -> Layer:
    """Rows sharing a prefix length go through the projector together."""
    key, value = receiver[0].clone(), receiver[1].clone()
    rows_by_length: dict[int, list[int]] = {}
    for row, length in enumerate(prefix_lengths):
        rows_by_length.setdefault(length, []).append(row)
    with torch.inference_mode():
        for length, rows in rows_by_length.items():
            index = torch.tensor(rows, dtype=torch.long, device=key.device)
            fused_key, fused_value = projector(
                _prefix(sender, index, length, dtype), _prefix(receiver, index, length, dtype)
            )
            key[index, :, :length] = fused_key.to(key.dtype)
            value[index, :, :length] = fused_value.to(value.dtype)
    return key, value


def fused_cache(
    relay: Relay,
    *,
    fuser: Fuser,
    receiver: Carrier,
    senders: Mapping[SenderSource, Carrier],
    donors: DonorAssignment | None,
) -> FusedCache:
    """``donors`` names each example's donor under a ``deranged`` relay."""
    if relay.transform == "zero":
        return FusedCache(
            layers=receiver.layers, prefix_lengths=(0,) * len(receiver.lengths), sender_lengths=None
        )
    sender = senders[relay.source]
    if relay.transform == "deranged":
        if donors is None:
            raise ValueError("a deranged relay needs a donor assignment")
        sender = sender.rows(donors.sources)
    prefix_lengths = tuple(
        min(sent, kept) for sent, kept in zip(sender.lengths, receiver.lengths, strict=True)
    )
    layers = tuple(
        _fused_layer(
            fuser.projectors[pair.projector],
            sender=sender.layers[pair.sender_layer],
            receiver=receiver.layers[pair.receiver_layer],
            prefix_lengths=prefix_lengths,
            dtype=fuser.dtype,
        )
        for pair in fuser.pairs
    )
    return FusedCache(layers=layers, prefix_lengths=prefix_lengths, sender_lengths=sender.lengths)
