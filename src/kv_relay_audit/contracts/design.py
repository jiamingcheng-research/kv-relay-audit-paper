"""The task, batches and arm choices shared by relay experiments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeVar

from pydantic import Field, model_validator

from kv_relay_audit.contracts.arms import PAPER_ARMS, Arm, Regime
from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.contracts.donors import DonorPolicy

RowT = TypeVar("RowT")

DERANGED_BATCH_SIZE = 20
"""The dataset balances donor labels within 20-example batches, so a deranged arm runs on them."""

TaskName = Literal["receiver_necessity", "gsm8k", "arc_challenge", "medqa"]
TASK_REGIMES: dict[TaskName, Regime] = {
    "receiver_necessity": "calibrated",
    "gsm8k": "natural",
    "arc_challenge": "natural",
    "medqa": "natural",
}


class LocalDataset(ContractModel):
    file: str
    """A JSONL file of records, relative to the experiment file."""


class HubDataset(ContractModel):
    """A Hugging Face dataset at a pinned revision; the task's split is the one read."""

    repo: str
    config: str
    revision: str


class TaskSpec(ContractModel):
    name: TaskName
    split: str
    """The split the ledger records name."""
    dataset: LocalDataset | HubDataset
    max_samples: int | None = Field(default=None, gt=0)
    """Keep the first ``max_samples`` records in task order (source ID order for MedQA)."""


class BatchGeometry(ContractModel):
    """Batch geometry. Deranged arms permute examples within each batch."""

    batches: int = Field(gt=0)
    batch_size: int = Field(gt=0)

    @property
    def examples(self) -> int:
        return self.batches * self.batch_size


def batches(items: Sequence[RowT], size: int) -> tuple[Sequence[RowT], ...]:
    return tuple(items[start : start + size] for start in range(0, len(items), size))


class ExperimentDesign(ContractModel):
    """What every experiment shares, whichever system runs it: its task, the arms it runs
    on each receiver seed, its batches, and how a deranged arm picks donors."""

    name: str
    task: TaskSpec
    geometry: BatchGeometry
    arms: tuple[str, ...]
    seeds: tuple[int, ...]
    donor_policy: DonorPolicy

    @property
    def regime(self) -> Regime:
        return TASK_REGIMES[self.task.name]

    @property
    def test_data_accessed(self) -> bool:
        return self.task.split == "test"

    @model_validator(mode="after")
    def _arms_fit_the_geometry(self) -> ExperimentDesign:
        if self.regime == "natural" and self.donor_policy == "metadata":
            raise ValueError("natural tasks have no donor metadata")
        regime_arms = PAPER_ARMS[self.regime]
        unknown = sorted(set(self.arms) - regime_arms.keys())
        if unknown:
            raise ValueError(f"unknown {self.regime} arms {unknown}")
        deranged = [name for name in self.arms if regime_arms[name].needs_donors]
        if deranged and self.geometry.batch_size != DERANGED_BATCH_SIZE:
            raise ValueError(
                f"deranged arms {deranged} need batch_size {DERANGED_BATCH_SIZE}, "
                f"experiment has {self.geometry.batch_size}"
            )
        return self

    def arm(self, name: str) -> Arm:
        if name not in self.arms:
            raise ValueError(
                f"experiment {self.name} has no arm {name}; its arms are {list(self.arms)}"
            )
        return PAPER_ARMS[self.regime][name]

    def receiver_seed(self, seed: int) -> int:
        if seed not in self.seeds:
            raise ValueError(
                f"experiment {self.name} has receiver seeds {list(self.seeds)}, not {seed}"
            )
        return seed

    def batched(self, items: Sequence[RowT]) -> tuple[Sequence[RowT], ...]:
        """``items`` in the experiment's batches; the dataset must fill the geometry exactly."""
        size = self.geometry.batch_size
        if len(items) != self.geometry.examples:
            raise ValueError(
                f"experiment {self.name} has {self.geometry.batches} batches of {size}, "
                f"the dataset has {len(items)} examples"
            )
        return batches(items, size)
