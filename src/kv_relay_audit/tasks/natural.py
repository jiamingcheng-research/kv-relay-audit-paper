"""Natural benchmarks: GSM8K, ARC-Challenge and MedQA through the unmodified LatentMAS
prompts.

Every role reads the same question; only the judger's instructions, the record
selection and the answer parser differ between benchmarks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, JsonValue

from kv_relay_audit.chat import ChatMessage, system_user_chat
from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.contracts.design import ExperimentDesign, TaskName
from kv_relay_audit.contracts.experiment import ParserContract
from kv_relay_audit.tasks.base import Role, Score
from kv_relay_audit.tasks.latentmas_prompts import sender_prompt


def natural_example_id(benchmark: TaskName, split: str, position: int) -> str:
    """The name the LatentMAS ledgers give the example at ``position``."""
    return f"{benchmark}-{split}-{position}"


@dataclass(frozen=True)
class NaturalItem:
    example_id: str
    """``{benchmark}-{split}-{position}``, as the LatentMAS ledgers name examples."""
    question: str
    gold: str
    metadata: BaseModel


class NoMetadata(ContractModel):
    pass


class Benchmark(Protocol):
    @property
    def name(self) -> TaskName: ...

    def items(
        self, records: Sequence[Mapping[str, Any]], *, split: str
    ) -> tuple[NaturalItem, ...]: ...

    def experiment_items(
        self, experiment: ExperimentDesign, records: Sequence[Mapping[str, Any]]
    ) -> tuple[NaturalItem, ...]: ...

    def judger_prompt(self, question: str, /) -> str: ...

    def score(self, text: str, gold: str, *, cap_hit: bool, contract: ParserContract) -> Score: ...


@dataclass(frozen=True)
class NaturalTask:
    """The judger reads the same prompt whether or not a cache is relayed."""

    benchmark: Benchmark
    system_message: str
    parser_contract: ParserContract

    def items(self, records: Sequence[Mapping[str, Any]], *, split: str) -> tuple[NaturalItem, ...]:
        return self.benchmark.items(records, split=split)

    def experiment_items(
        self, experiment: ExperimentDesign, records: Sequence[Mapping[str, Any]]
    ) -> tuple[NaturalItem, ...]:
        return self.benchmark.experiment_items(experiment, records)

    def messages(self, item: NaturalItem, *, role: Role, arm: Arm) -> list[ChatMessage]:
        content = (
            self.benchmark.judger_prompt(item.question)
            if role == "judger"
            else sender_prompt(role, item.question)
        )
        return system_user_chat(self.system_message, content)

    def score(self, text: str, item: NaturalItem, *, cap_hit: bool) -> Score:
        return self.benchmark.score(text, item.gold, cap_hit=cap_hit, contract=self.parser_contract)

    def telemetry(
        self, item: NaturalItem, *, arm: Arm, prompts: Mapping[Role, str]
    ) -> dict[str, JsonValue]:
        return {}
