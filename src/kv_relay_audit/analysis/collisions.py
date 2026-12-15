"""Gold collisions under an experiment's donor policy: examples whose deranged donor has the
same gold answer. A property of the example selection; no model outputs are read."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, Protocol, TypeVar

from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.contracts.donors import DonorAssignment
from kv_relay_audit.jsonl import write_json


class Graded(Protocol):
    @property
    def gold(self) -> str | None: ...


ItemT = TypeVar("ItemT", bound=Graded)


class ExperimentCollisions(ContractModel):
    experiment: str
    examples: int
    collisions: int


class GoldCollisions(ContractModel):
    schema_version: Literal[1] = 1
    experiments: tuple[ExperimentCollisions, ...]


def gold_collisions(
    experiment: str,
    batches: Sequence[Sequence[ItemT]],
    donors: Callable[[Sequence[ItemT]], DonorAssignment],
) -> ExperimentCollisions:
    collisions = sum(
        batch[row].gold == batch[source].gold
        for batch in batches
        for row, source in enumerate(donors(batch).sources)
    )
    return ExperimentCollisions(
        experiment=experiment, examples=sum(len(batch) for batch in batches), collisions=collisions
    )


def write_collisions(collisions: GoldCollisions, path: Path) -> None:
    write_json(collisions, path)


def read_collisions(path: Path) -> GoldCollisions:
    return GoldCollisions.model_validate_json(path.read_bytes())
