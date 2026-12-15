"""Per-experiment aggregates: the counts every statistic is computed from.

One aggregate holds, per (receiver seed, arm), whole-run and per-batch counts,
and, per seed and arm pair, the paired 2x2 table over the shared examples.
Batch-level contrasts (including the worst-case parse resolution, which scores
a treatment parse failure wrong and a control parse failure right) need only
the per-batch counts; the example-level bootstrap needs only the 2x2 tables.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from kv_relay_audit.analysis.outcomes import LedgerFormat, Outcome
from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.jsonl import write_json

AGGREGATE_SCHEMA_VERSION = 1


class RunCounts(ContractModel):
    """An arm's counts at one receiver seed, read from its ledger. Parse and cap counts
    are None where the ledger records no parse outcome; donor matches are None where it
    records no donor label."""

    seed: int
    arm: str
    examples: int
    correct: int
    parse_passed: int | None
    cap_hits: int | None
    donor_label_matches: int | None
    """Predictions equal to the donor example's answer label; parse failures never match."""
    batch_examples: tuple[int, ...]
    batch_correct: tuple[int, ...]
    batch_parsed_correct: tuple[int, ...] | None
    batch_parse_failures: tuple[int, ...] | None
    batch_cap_hits: tuple[int, ...] | None

    @property
    def accuracy(self) -> float:
        return self.correct / self.examples

    @property
    def parsed(self) -> int:
        """Parsed outputs; only for runs whose ledger records parse outcomes."""
        if self.parse_passed is None:
            raise ValueError(f"seed {self.seed} arm {self.arm} records no parse outcomes")
        return self.parse_passed


class PairCounts(ContractModel):
    """Correctness of two arms on the same examples at one seed."""

    seed: int
    treatment: str
    control: str
    both_correct: int
    treatment_only: int
    control_only: int
    neither_correct: int

    @property
    def examples(self) -> int:
        return self.both_correct + self.treatment_only + self.control_only + self.neither_correct

    def swapped(self) -> PairCounts:
        return PairCounts(
            seed=self.seed,
            treatment=self.control,
            control=self.treatment,
            both_correct=self.both_correct,
            treatment_only=self.control_only,
            control_only=self.treatment_only,
            neither_correct=self.neither_correct,
        )


class ExperimentAggregate(ContractModel):
    schema_version: Literal[1] = AGGREGATE_SCHEMA_VERSION
    kind: Literal["ledger-aggregate"] = "ledger-aggregate"
    name: str
    ledger_format: (
        LedgerFormat
        | Literal["latent-ledger-registry", "latent-ledger-natural", "latent-ledger-hlfr"]
    )
    """Source layout, including the archived formats of the bundled counts."""
    sources: tuple[str, ...]
    """The ledger files, relative to the directory they share."""
    runs: tuple[RunCounts, ...]
    pairs: tuple[PairCounts, ...]

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(run.seed for run in self.runs))

    def run(self, seed: int, arm: str) -> RunCounts:
        matches = [run for run in self.runs if run.seed == seed and run.arm == arm]
        if not matches:
            raise KeyError(f"{self.name} has no {arm} run at seed {seed}")
        (match,) = matches
        return match

    def pair(self, seed: int, treatment: str, control: str) -> PairCounts:
        for pair in self.pairs:
            if pair.seed == seed and (pair.treatment, pair.control) == (treatment, control):
                return pair
            if pair.seed == seed and (pair.treatment, pair.control) == (control, treatment):
                return pair.swapped()
        raise KeyError(f"{self.name} has no {treatment}/{control} pair at seed {seed}")


def _optional_count(
    outcomes: Sequence[Outcome], field: Literal["parse_passed", "cap_hit"]
) -> int | None:
    values = [getattr(outcome, field) for outcome in outcomes]
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError(f"{field} is recorded for some examples of a run but not all")
    return sum(values)


def _batch_column(
    batches: Sequence[Sequence[Outcome]], count: int | None, column: Callable[[Outcome], bool]
) -> tuple[int, ...] | None:
    return None if count is None else tuple(sum(map(column, batch)) for batch in batches)


def _run_counts(seed: int, arm: str, outcomes: Sequence[Outcome]) -> RunCounts:
    example_ids = [outcome.example_id for outcome in outcomes]
    if len(set(example_ids)) != len(example_ids):
        raise ValueError(f"seed {seed} arm {arm} has duplicate example ids")
    batch_indices = sorted({outcome.batch_index for outcome in outcomes})
    if batch_indices != list(range(len(batch_indices))):
        raise ValueError(f"seed {seed} arm {arm} batches are not contiguous from 0")
    batches = [
        [outcome for outcome in outcomes if outcome.batch_index == index] for index in batch_indices
    ]
    parse_passed = _optional_count(outcomes, "parse_passed")
    cap_hits = _optional_count(outcomes, "cap_hit")
    donor_outcomes = [outcome for outcome in outcomes if outcome.donor_label is not None]
    if donor_outcomes and len(donor_outcomes) != len(outcomes):
        raise ValueError(f"seed {seed} arm {arm} records donor labels for some examples only")
    return RunCounts(
        seed=seed,
        arm=arm,
        examples=len(outcomes),
        correct=sum(outcome.correct for outcome in outcomes),
        parse_passed=parse_passed,
        cap_hits=cap_hits,
        donor_label_matches=(
            sum(outcome.prediction == outcome.donor_label for outcome in donor_outcomes)
            if donor_outcomes
            else None
        ),
        batch_examples=tuple(len(batch) for batch in batches),
        batch_correct=tuple(sum(outcome.correct for outcome in batch) for batch in batches),
        batch_parsed_correct=_batch_column(
            batches, parse_passed, lambda outcome: outcome.correct and bool(outcome.parse_passed)
        ),
        batch_parse_failures=_batch_column(
            batches, parse_passed, lambda outcome: not outcome.parse_passed
        ),
        batch_cap_hits=_batch_column(batches, cap_hits, lambda outcome: bool(outcome.cap_hit)),
    )


def _pair_counts(seed: int, treatment: Sequence[Outcome], control: Sequence[Outcome]) -> PairCounts:
    control_correct = {outcome.example_id: outcome.correct for outcome in control}
    if set(control_correct) != {outcome.example_id for outcome in treatment}:
        raise ValueError(
            f"seed {seed}: {treatment[0].arm} and {control[0].arm} cover different examples"
        )
    joint = [(outcome.correct, control_correct[outcome.example_id]) for outcome in treatment]
    return PairCounts(
        seed=seed,
        treatment=treatment[0].arm,
        control=control[0].arm,
        both_correct=joint.count((True, True)),
        treatment_only=joint.count((True, False)),
        control_only=joint.count((False, True)),
        neither_correct=joint.count((False, False)),
    )


def _relative_sources(paths: Sequence[Path]) -> tuple[str, ...]:
    resolved = [path.absolute() for path in paths]
    shared = Path(os.path.commonpath([path.parent for path in resolved]))
    return tuple(path.relative_to(shared).as_posix() for path in resolved)


def aggregate(
    name: str,
    ledger_format: LedgerFormat,
    paths: Sequence[Path],
    outcomes: Sequence[Outcome],
) -> ExperimentAggregate:
    models = {outcome.model for outcome in outcomes}
    if len(models) > 1:
        raise ValueError(
            f"{name}: the ledgers come from different models {sorted(map(str, models))}"
        )
    seeds = sorted({outcome.seed for outcome in outcomes})
    arms = tuple(dict.fromkeys(outcome.arm for outcome in outcomes))
    grouped = {
        (seed, arm): [outcome for outcome in outcomes if (outcome.seed, outcome.arm) == (seed, arm)]
        for seed in seeds
        for arm in arms
    }
    present = {key: rows for key, rows in grouped.items() if rows}
    return ExperimentAggregate(
        name=name,
        ledger_format=ledger_format,
        sources=_relative_sources(paths),
        runs=tuple(_run_counts(seed, arm, rows) for (seed, arm), rows in present.items()),
        pairs=tuple(
            _pair_counts(seed, present[(seed, treatment)], present[(seed, control)])
            for seed in seeds
            for treatment, control in itertools.combinations(arms, 2)
            if (seed, treatment) in present and (seed, control) in present
        ),
    )


def write_aggregate(experiment: ExperimentAggregate, path: Path) -> None:
    write_json(experiment, path)


def read_aggregate(path: Path) -> ExperimentAggregate:
    return ExperimentAggregate.model_validate_json(path.read_bytes())


def read_aggregates(directory: Path) -> dict[str, ExperimentAggregate]:
    by_name: dict[str, tuple[Path, ExperimentAggregate]] = {}
    for path in sorted(directory.glob("*.json")):
        experiment = read_aggregate(path)
        name = experiment.name
        if name in by_name:
            previous, _ = by_name[name]
            raise ValueError(f"duplicate aggregate {name!r} in {previous} and {path}")
        by_name[name] = path, experiment
    return {name: experiment for name, (_, experiment) in by_name.items()}
