"""The natural benchmarks by task name."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from kv_relay_audit.contracts.design import ExperimentDesign, TaskName
from kv_relay_audit.contracts.experiment import ParserContract
from kv_relay_audit.tasks.answers import answer_matches, parse_boxed_choice, parse_boxed_number
from kv_relay_audit.tasks.base import Score, leading_items
from kv_relay_audit.tasks.latentmas_prompts import arc_judger_prompt, gsm8k_judger_prompt
from kv_relay_audit.tasks.medqa import MedQABenchmark
from kv_relay_audit.tasks.natural import Benchmark, NaturalItem, natural_example_id
from kv_relay_audit.tasks.readers import arc_item, gsm8k_item


@dataclass(frozen=True)
class BoxedBenchmark:
    """Examples are records in dataset order, named by position; the judger boxes its
    answer, and the generation cap does not enter the score."""

    name: TaskName
    read_item: Callable[[Mapping[str, Any], str], NaturalItem]
    judger_prompt: Callable[[str], str]
    parse_answer: Callable[[str], str | None]

    def items(self, records: Sequence[Mapping[str, Any]], *, split: str) -> tuple[NaturalItem, ...]:
        return tuple(
            self.read_item(record, natural_example_id(self.name, split, position))
            for position, record in enumerate(records)
        )

    def experiment_items(
        self, experiment: ExperimentDesign, records: Sequence[Mapping[str, Any]]
    ) -> tuple[NaturalItem, ...]:
        return leading_items(self.items, experiment, records)

    def score(self, text: str, gold: str, *, cap_hit: bool, contract: ParserContract) -> Score:
        """Exact match of the normalized boxed answer."""
        prediction = self.parse_answer(text)
        return Score(
            prediction=prediction, correct=answer_matches(prediction, gold), parse_reason=None
        )


GSM8K = BoxedBenchmark(
    name="gsm8k",
    read_item=gsm8k_item,
    judger_prompt=gsm8k_judger_prompt,
    parse_answer=parse_boxed_number,
)
ARC_CHALLENGE = BoxedBenchmark(
    name="arc_challenge",
    read_item=arc_item,
    judger_prompt=arc_judger_prompt,
    parse_answer=parse_boxed_choice,
)
MEDQA = MedQABenchmark()
BENCHMARKS: dict[TaskName, Benchmark] = {
    benchmark.name: benchmark for benchmark in (GSM8K, ARC_CHALLENGE, MEDQA)
}
