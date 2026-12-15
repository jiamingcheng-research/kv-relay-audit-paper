"""Per-example outcomes from the native, extension and bolt-on ledgers.

Every reader reduces a ledger to the fields the analysis counts. The arm comes
from the record's arm field, never from the file name or a cache transform
event's ``rule`` string.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, JsonValue, RootModel

from kv_relay_audit.contracts.c2c import C2CArmRun, C2CProseBatch, C2CRegistryBatch
from kv_relay_audit.contracts.hlfr import (
    DRAFT,
    RANDOM_TOKEN,
    EditorOutcome,
    HLFRExperimentRecord,
    HLFRIdentity,
    RandomTokenRecord,
)
from kv_relay_audit.contracts.kvcomm import KVCommRecord
from kv_relay_audit.jsonl import read_jsonl, read_ledger


@dataclass(frozen=True)
class Outcome:
    model: str | None
    """The receiver checkpoint, where the ledger records it."""
    seed: int
    arm: str
    example_id: str
    batch_index: int
    correct: bool
    parse_passed: bool | None
    """None where the ledger records no parse outcome."""
    cap_hit: bool | None
    prediction: str | None
    donor_label: str | None
    """The answer label of the example a deranged cache came from, where recorded."""


def _donor_label(metadata: Mapping[str, JsonValue], example_id: str) -> str | None:
    label = metadata.get("donor_label")
    if label is not None and not isinstance(label, str):
        raise ValueError(f"{example_id}: donor_label is {label!r}, not a label")
    return label


def _kv_relay_audit(path: Path) -> Iterator[Outcome]:
    """A ledger may hold several appended runs; each run's batches count from its own
    first record."""
    run_positions: Counter[tuple[int, str]] = Counter()
    for record in read_ledger(path):
        run = (record.identity.seed, record.identity.config.arm)
        position = run_positions[run]
        run_positions[run] += 1
        yield Outcome(
            model=record.identity.model,
            seed=record.identity.seed,
            arm=record.identity.config.arm,
            example_id=record.identity.example_id,
            batch_index=position // record.batch.size,
            correct=record.outcome.correct,
            parse_passed=record.receiver.parse_passed,
            cap_hit=record.receiver.generation_cap_hit,
            prediction=record.outcome.prediction,
            donor_label=_donor_label(record.receiver.example_metadata, record.identity.example_id),
        )


def _kvcomm(path: Path) -> Iterator[Outcome]:
    for record in read_jsonl(path, KVCommRecord):
        yield Outcome(
            model=record.identity.model,
            seed=record.identity.seed,
            arm=record.receiver.arm,
            example_id=record.identity.example_id,
            batch_index=record.receiver.batch_index,
            correct=record.outcome.correct,
            parse_passed=record.outcome.parse_passed,
            cap_hit=record.outcome.generation_cap_hit,
            prediction=record.outcome.parsed_label,
            donor_label=None,
        )


def _c2c_outcomes(
    path: Path, arms: Sequence[C2CArmRun], *, seed: int, batch_index: int
) -> Iterator[Outcome]:
    for arm in arms:
        for example in arm.examples:
            if example.batch_index != batch_index:
                raise ValueError(f"{path.name}: {example.example_id} is not in this batch")
            yield Outcome(
                model=None,
                seed=seed,
                arm=arm.arm,
                example_id=example.example_id,
                batch_index=batch_index,
                correct=example.correct,
                parse_passed=example.parse_passed,
                cap_hit=example.cap_hit,
                prediction=example.parsed_label,
                donor_label=None,
            )


def _c2c_registry(path: Path) -> Iterator[Outcome]:
    document = C2CRegistryBatch.model_validate_json(path.read_bytes())
    yield from _c2c_outcomes(
        path,
        document.arms,
        seed=document.identity.receiver_seed,
        batch_index=document.batch_index,
    )


def _c2c_prose(path: Path) -> Iterator[Outcome]:
    document = C2CProseBatch.model_validate_json(path.read_bytes())
    yield from _c2c_outcomes(
        path, document.arms, seed=document.receiver_seed, batch_index=document.batch_index
    )


def _hlfr_outcome(
    identity: HLFRIdentity,
    arm: str,
    *,
    correct: bool,
    parse_passed: bool,
    cap_hit: bool,
    prediction: str | None,
) -> Outcome:
    return Outcome(
        model=identity.model,
        seed=identity.seed,
        arm=arm,
        example_id=identity.example_id,
        batch_index=identity.batch_index,
        correct=correct,
        parse_passed=parse_passed,
        cap_hit=cap_hit,
        prediction=prediction,
        donor_label=None,
    )


def _hlfr_edit_outcome(identity: HLFRIdentity, arm: str, outcome: EditorOutcome) -> Outcome:
    """An edit's parse outcome is whether the output carries a decision."""
    return _hlfr_outcome(
        identity,
        arm,
        correct=outcome.correct,
        parse_passed=outcome.decision is not None,
        cap_hit=outcome.generation.cap_hit,
        prediction=outcome.prediction,
    )


class _HLFRLine(
    RootModel[Annotated[HLFRExperimentRecord | RandomTokenRecord, Field(discriminator="kind")]]
):
    pass


def _hlfr(path: Path) -> Iterator[Outcome]:
    """A bolt-on run's ledger yields the drafts as the ``draft`` arm beside its
    conditions; a random-token ledger yields only its ``random_token`` arm."""
    for line in read_jsonl(path, _HLFRLine):
        record = line.root
        identity = record.identity
        if isinstance(record, RandomTokenRecord):
            yield _hlfr_edit_outcome(identity, RANDOM_TOKEN, record.outcome)
            continue
        draft = record.draft
        yield _hlfr_outcome(
            identity,
            DRAFT,
            correct=draft.correct,
            parse_passed=draft.prediction is not None,
            cap_hit=draft.generation.cap_hit,
            prediction=draft.prediction,
        )
        for condition, outcome in record.conditions.items():
            yield _hlfr_edit_outcome(identity, condition, outcome)


LedgerFormat = Literal["kv-relay-audit", "kvcomm", "c2c-registry", "c2c-prose", "hlfr"]

READERS: dict[LedgerFormat, Callable[[Path], Iterator[Outcome]]] = {
    "kv-relay-audit": _kv_relay_audit,
    "kvcomm": _kvcomm,
    "c2c-registry": _c2c_registry,
    "c2c-prose": _c2c_prose,
    "hlfr": _hlfr,
}


def read_outcomes(ledger_format: LedgerFormat, paths: Sequence[Path]) -> tuple[Outcome, ...]:
    reader = READERS[ledger_format]
    return tuple(outcome for path in paths for outcome in reader(path))
