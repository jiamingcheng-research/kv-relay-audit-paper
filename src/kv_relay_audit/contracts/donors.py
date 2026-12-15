"""Donor assignments for the deranged transform.

A donor assignment maps each example of a batch to the example whose cache
rows it receives: a complete permutation without fixed points. Policies
produce assignments; the cache transform only consumes them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol

from pydantic import field_validator

from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.contracts.base import ContractModel


class DonorAssignment(ContractModel):
    sources: tuple[int, ...]

    @field_validator("sources")
    @classmethod
    def _derangement(cls, sources: tuple[int, ...]) -> tuple[int, ...]:
        if len(sources) < 2:
            raise ValueError("a donor assignment needs at least two examples")
        if sorted(sources) != list(range(len(sources))):
            raise ValueError("donor sources must form a complete permutation")
        if any(source == row for row, source in enumerate(sources)):
            raise ValueError("donor sources must not contain fixed points")
        return sources

    @property
    def batch_size(self) -> int:
        return len(self.sources)


class DonorMetadata(ContractModel):
    """The donor a dataset record names: its own row and its donor's row in the batch."""

    batch_offset: int
    donor_batch_offset: int
    donor_example_id: str


class DonorTagged(Protocol):
    @property
    def example_id(self) -> str: ...

    @property
    def metadata(self) -> DonorMetadata: ...


def cyclic_donors(batch_size: int) -> DonorAssignment:
    """Each example receives the next example's cache; the last receives the first's."""
    return DonorAssignment(sources=tuple((row + 1) % batch_size for row in range(batch_size)))


def donors_from_metadata(items: Sequence[DonorTagged]) -> DonorAssignment:
    """Read the donor each dataset record names in ``metadata.donor_batch_offset``."""
    example_ids = [item.example_id for item in items]
    sources = []
    for row, item in enumerate(items):
        if item.metadata.batch_offset != row:
            raise ValueError(f"record {example_ids[row]} sits at row {row}, not its batch_offset")
        source = item.metadata.donor_batch_offset
        if item.metadata.donor_example_id != example_ids[source]:
            raise ValueError(f"record {example_ids[row]} names a donor outside its batch row")
        sources.append(source)
    return DonorAssignment(sources=tuple(sources))


DonorPolicy = Literal["cyclic", "metadata"]

DONOR_POLICIES: dict[DonorPolicy, Callable[[Sequence[Any]], DonorAssignment]] = {
    "cyclic": lambda items: cyclic_donors(len(items)),
    "metadata": donors_from_metadata,
}


def batch_donors(arm: Arm, policy: DonorPolicy, items: Sequence[Any]) -> DonorAssignment | None:
    return DONOR_POLICIES[policy](items) if arm.needs_donors else None
