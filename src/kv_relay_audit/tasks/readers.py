# The GSM8K and ARC-Challenge readers are derived from data.py of LatentMAS
# (https://github.com/Gen-Verse/LatentMAS, commit 9a9e4d33), Copyright the
# LatentMAS authors, licensed under the Apache License, Version 2.0.
# Changes: the readers validate one record at a time instead of loading the
# dataset, the GSM8K gold reader treats thousands separators as part of the
# number (1,080 is 1080, not 1), and a record without a gold answer is rejected.
"""GSM8K and ARC-Challenge records as natural examples."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import Field

from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.tasks.answers import NUMBER, normalize_answer, strip_thousands_separators
from kv_relay_audit.tasks.natural import NaturalItem, NoMetadata


class GSM8KRecord(ContractModel):
    question: str
    answer: str


def gsm8k_item(record: Mapping[str, Any], example_id: str) -> NaturalItem:
    """The gold answer is the number after the reference solution's ``####``."""
    parsed = GSM8KRecord.model_validate(record)
    gold = re.search(rf"####\s*({NUMBER})", parsed.answer)
    if gold is None:
        raise ValueError(f"{example_id} has no gold number after ####")
    return NaturalItem(
        example_id=example_id,
        question=parsed.question.strip(),
        gold=normalize_answer(strip_thousands_separators(gold[1])),
        metadata=NoMetadata(),
    )


class ARCChoices(ContractModel):
    text: tuple[str, ...]
    label: tuple[str, ...]


class ARCRecord(ContractModel):
    id: str
    question: str
    choices: ARCChoices
    answer_key: str = Field(alias="answerKey")


class ARCMetadata(ContractModel):
    id: str


ARC_NUMERIC_LABELS = {"1": "a", "2": "b", "3": "c", "4": "d"}


def _lowercase_arc_label(label: str) -> str:
    stripped = label.strip()
    return ARC_NUMERIC_LABELS.get(stripped, stripped.lower())


def arc_item(record: Mapping[str, Any], example_id: str) -> NaturalItem:
    """Options become ``a: text`` lines; numeric labels map to letters."""
    parsed = ARCRecord.model_validate(record)
    options = [
        f"{_lowercase_arc_label(label)}: {text.strip()}"
        for label, text in zip(parsed.choices.label, parsed.choices.text, strict=True)
    ]
    answer = parsed.answer_key.strip()
    if not answer:
        raise ValueError(f"{example_id} has no answer key")
    return NaturalItem(
        example_id=example_id,
        question=parsed.question.strip() + "\n" + "\n".join(options),
        gold=_lowercase_arc_label(answer),
        metadata=ARCMetadata(id=parsed.id),
    )
