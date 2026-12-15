"""The task protocol the relay calls."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, JsonValue

from kv_relay_audit.chat import ChatMessage
from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.contracts.design import ExperimentDesign

Role = Literal["planner", "critic", "refiner", "judger"]


@dataclass(frozen=True)
class Score:
    prediction: str | None
    correct: bool
    parse_reason: str | None

    @property
    def parse_passed(self) -> bool:
        return self.prediction is not None


class Example(Protocol):
    @property
    def example_id(self) -> str: ...

    @property
    def metadata(self) -> BaseModel:
        """Dataset fields the ledger records with each example."""
        ...


ItemT = TypeVar("ItemT", bound=Example)
ItemsReader = Callable[..., tuple[ItemT, ...]]


def leading_items(
    read_items: ItemsReader[ItemT],
    experiment: ExperimentDesign,
    records: Sequence[Mapping[str, Any]],
) -> tuple[ItemT, ...]:
    """The first ``max_samples`` records of the split in dataset order, all of them without
    a cap, read by ``read_items(records, split=...)``."""
    task = experiment.task
    selected = records if task.max_samples is None else records[: task.max_samples]
    return read_items(selected, split=task.split)


class Task(Protocol[ItemT]):
    """What the relay needs from a task; one instance serves one backbone."""

    def items(self, records: Sequence[Mapping[str, Any]], *, split: str) -> tuple[ItemT, ...]:
        """Validate dataset records, in order, into examples."""
        ...

    def experiment_items(
        self, experiment: ExperimentDesign, records: Sequence[Mapping[str, Any]]
    ) -> tuple[ItemT, ...]:
        """The examples ``experiment`` runs, selected from every record of its split."""
        ...

    def messages(self, item: ItemT, *, role: Role, arm: Arm) -> list[ChatMessage]:
        """The chat ``role`` reads for ``item`` under ``arm``."""
        ...

    def score(self, text: str, item: ItemT, *, cap_hit: bool) -> Score: ...

    def telemetry(
        self, item: ItemT, *, arm: Arm, prompts: Mapping[Role, str]
    ) -> dict[str, JsonValue]:
        """Task-specific per-item record fields, given each role's rendered prompt."""
        ...
