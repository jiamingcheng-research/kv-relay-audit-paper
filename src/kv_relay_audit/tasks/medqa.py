# The MedQA reader is derived from data.py of LatentMAS
# (https://github.com/Gen-Verse/LatentMAS, commit 9a9e4d33), Copyright the
# LatentMAS authors, licensed under the Apache License, Version 2.0.
# Changes: the reader validates one selected record at a time instead of loading
# the dataset, selects a multiple-choice subset by source ID, and the judger
# answers with a FINAL field.
"""MedQA: examples selected by source ID, answered with a ``FINAL: X`` field."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import Field, StringConstraints

from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.contracts.design import ExperimentDesign, TaskName
from kv_relay_audit.contracts.experiment import ParserContract
from kv_relay_audit.tasks.answers import LABELS, Label, score_final_label
from kv_relay_audit.tasks.base import Score
from kv_relay_audit.tasks.latentmas_prompts import medqa_judger_prompt
from kv_relay_audit.tasks.natural import NaturalItem, natural_example_id

MedQAText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class MedQAData(ContractModel):
    question: MedQAText = Field(alias="Question")
    options: Mapping[Label, MedQAText] = Field(alias="Options", min_length=len(LABELS))
    correct_option: MedQAText = Field(alias="Correct Option")
    correct_answer: MedQAText = Field(alias="Correct Answer")


class MedQAItemMetadata(ContractModel):
    batch_index: int
    batch_offset: int
    selected_position: int
    source_row_index: int
    dataset_example_id: str
    source_id: str


def _source_rows(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Each record's stripped source ID and its dataset position."""
    rows: dict[str, int] = {}
    for row, record in enumerate(records):
        source_id = record["id"]
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("MedQA source IDs must be non-empty strings")
        source_id = source_id.strip()
        if source_id in rows:
            raise ValueError("MedQA source IDs must be unique")
        rows[source_id] = row
    return rows


def medqa_item(data: MedQAData, *, example_id: str, metadata: MedQAItemMetadata) -> NaturalItem:
    options = data.options
    gold = data.correct_option.upper()
    if gold not in LABELS or options[gold] != data.correct_answer:
        raise ValueError(f"{example_id}: MedQA answer does not match its option")
    return NaturalItem(
        example_id=example_id,
        question="\n".join([data.question, *(f"{label}. {options[label]}" for label in LABELS)]),
        gold=gold,
        metadata=metadata,
    )


def select_medqa_items(
    records: Sequence[Mapping[str, Any]],
    *,
    split: str,
    max_samples: int | None,
    batch_size: int,
) -> tuple[NaturalItem, ...]:
    """The first ``max_samples`` source IDs in UTF-8 order, with their dataset positions."""
    rows = _source_rows(records)
    selected = sorted(rows, key=str.encode)[:max_samples]
    items = []
    for position, source_id in enumerate(selected):
        row = rows[source_id]
        batch, offset = divmod(position, batch_size)
        metadata = MedQAItemMetadata(
            source_id=source_id,
            source_row_index=row,
            dataset_example_id=f"medqa-{split}-{position:04d}",
            selected_position=position,
            batch_index=batch,
            batch_offset=offset,
        )
        items.append(
            medqa_item(
                MedQAData.model_validate(records[row]["data"]),
                example_id=natural_example_id("medqa", split, position),
                metadata=metadata,
            )
        )
    return tuple(items)


@dataclass(frozen=True)
class MedQABenchmark:
    name: TaskName = "medqa"

    def items(self, records: Sequence[Mapping[str, Any]], *, split: str) -> tuple[NaturalItem, ...]:
        raise ValueError(
            "MedQA examples are selected by source ID for an experiment's batches; "
            "read them with experiment_items"
        )

    def experiment_items(
        self, experiment: ExperimentDesign, records: Sequence[Mapping[str, Any]]
    ) -> tuple[NaturalItem, ...]:
        return select_medqa_items(
            records,
            split=experiment.task.split,
            max_samples=experiment.task.max_samples,
            batch_size=experiment.geometry.batch_size,
        )

    def judger_prompt(self, question: str) -> str:
        return medqa_judger_prompt(question)

    def score(self, text: str, gold: str, *, cap_hit: bool, contract: ParserContract) -> Score:
        """The ``FINAL: X`` field under the backbone's parser contract."""
        return score_final_label(text, gold, cap_hit=cap_hit, contract=contract)
