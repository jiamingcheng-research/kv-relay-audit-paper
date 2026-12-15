"""The bolt-on experiment: its spec and its ledger records.

An editor drafts an answer; a critic writes a falsification report on the draft;
the editor then decides to keep or replace its draft under each condition, reading
the report as text (``visible``), or 16 continuous slots after its prompt built from
the critic's suppressed alternatives (``hidden``), from another example's critic
(``shuffled``), or zero vectors (``null``). The random-token follow-up fills the
slots with embeddings of uniformly drawn vocabulary tokens.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, get_args

from pydantic import Field, model_validator

from kv_relay_audit.contracts.base import ContractModel, read_toml
from kv_relay_audit.contracts.design import HubDataset, LocalDataset, RowT, batches
from kv_relay_audit.contracts.experiment import BackboneSpec
from kv_relay_audit.contracts.runtime import LedgerConfig, RuntimeEnvironment

Condition = Literal["null", "visible", "hidden", "shuffled"]
CONDITIONS: tuple[Condition, ...] = get_args(Condition)
"""What the bolt-on experiment runs on every batch, in order."""
RANDOM_TOKEN: Final = "random_token"
DRAFT: Final = "draft"
"""The arm name the analysis gives the shared drafts."""
GenerationCall = Literal["draft", "critic", "null", "visible", "hidden", "shuffled", "random_token"]
Decision = Literal["KEEP", "REPLACE"]
HLFRTaskName = Literal["gsm8k", "arc_challenge"]


class HLFRTask(ContractModel):
    name: HLFRTaskName
    split: str
    dataset: LocalDataset | HubDataset
    first: int = Field(ge=0)
    """The dataset position of the first example."""
    examples: int = Field(gt=0)


class Slots(ContractModel):
    count: int = Field(gt=0)
    alternatives: int = Field(gt=0)
    """Suppressed alternatives per critic step: the top-ranked tokens after the chosen one."""


class HLFRDecoding(ContractModel):
    """Greedy decoding throughout; the caps are per role."""

    draft_max_new_tokens: int = Field(gt=0)
    critic_max_new_tokens: int = Field(gt=0)
    editor_max_new_tokens: int = Field(gt=0)


class HLFRExperimentSpec(ContractModel):
    name: str
    editor: BackboneSpec
    """Drafts, and decides under each condition."""
    critic: BackboneSpec
    task: HLFRTask
    batch_size: int = Field(ge=2)
    """The shuffled condition rotates slots within a batch, so a batch holds two or more."""
    slots: Slots
    decoding: HLFRDecoding
    seed: int
    """Seeds the random-token follow-up's token draws."""

    @model_validator(mode="after")
    def _batches_fill_the_examples(self) -> HLFRExperimentSpec:
        if self.task.examples % self.batch_size:
            raise ValueError(
                f"{self.task.examples} examples do not fill batches of {self.batch_size}"
            )
        return self

    def batched(self, items: Sequence[RowT]) -> tuple[Sequence[RowT], ...]:
        return batches(items, self.batch_size)


def load_hlfr_experiment(path: Path) -> HLFRExperimentSpec:
    return read_toml(path, HLFRExperimentSpec)


class Generation(ContractModel):
    text: str
    token_ids: tuple[int, ...]
    """Generated ids up to and including the first EOS, without padding."""
    input_tokens: int
    """Prompt tokens, padding and injected slots excluded."""
    cap_hit: bool


class EditorOutcome(ContractModel):
    decision: Decision | None
    """The first ``DECISION: KEEP`` or ``DECISION: REPLACE`` anywhere in the output."""
    checked_prediction: str | None
    """The answer in the editor's own output."""
    prediction: str | None
    """The draft's answer on KEEP, the checked answer on REPLACE, None without a decision."""
    correct: bool
    slot_source_example_id: str | None
    """The example whose critic built the slots; None for null, visible and random_token."""
    generation: Generation


class Draft(ContractModel):
    prediction: str | None
    correct: bool
    generation: Generation


class HLFRRunConfig(LedgerConfig[HLFRExperimentSpec]):
    runtime: RuntimeEnvironment
    critic_runtime: RuntimeEnvironment | None
    """None for the random-token follow-up, which runs no critic."""


class HLFRIdentity(ContractModel):
    task: HLFRTaskName
    split: str
    example_id: str
    batch_index: int
    model: str
    """The editor checkpoint."""
    seed: int
    config: HLFRRunConfig


class BatchWallTime(ContractModel):
    size: int
    wall_sec: Mapping[GenerationCall, float]
    """Per generation call (draft, critic, one per condition), shared by the batch."""


class HLFRExperimentRecord(ContractModel):
    kind: Literal["hlfr-kill-cell"] = "hlfr-kill-cell"
    schema_version: Literal[1] = 1
    identity: HLFRIdentity
    question: str
    gold: str
    draft: Draft
    critic: Generation
    conditions: Mapping[Condition, EditorOutcome]
    batch: BatchWallTime


class RandomTokenRecord(ContractModel):
    kind: Literal["hlfr-random-token"] = "hlfr-random-token"
    schema_version: Literal[1] = 1
    identity: HLFRIdentity
    prefix_token_ids: tuple[int, ...]
    outcome: EditorOutcome
    batch: BatchWallTime
