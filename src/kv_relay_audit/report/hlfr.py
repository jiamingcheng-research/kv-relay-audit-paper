"""Readouts of the bolt-on experiment and its random-token follow-up: per condition, the net
correction (examples the editor flipped wrong-to-correct minus correct-to-wrong
relative to the shared drafts) and the compliance (outputs carrying a decision),
per task and pooled over both."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from kv_relay_audit.analysis.aggregate import ExperimentAggregate
from kv_relay_audit.contracts.hlfr import CONDITIONS, DRAFT, RANDOM_TOKEN
from kv_relay_audit.report.common import pp
from kv_relay_audit.report.design import HLFR_EXPERIMENTS
from kv_relay_audit.report.document import HLFR, ConditionCorrection, Correction

HLFR_CONDITIONS = (*CONDITIONS, RANDOM_TOKEN)


@dataclass(frozen=True)
class _Counts:
    wrong_to_correct: int
    correct_to_wrong: int
    decisions: int
    examples: int

    def __add__(self, other: _Counts) -> _Counts:
        return _Counts(
            self.wrong_to_correct + other.wrong_to_correct,
            self.correct_to_wrong + other.correct_to_wrong,
            self.decisions + other.decisions,
            self.examples + other.examples,
        )

    def correction(self) -> Correction:
        return Correction(
            wrong_to_correct=self.wrong_to_correct,
            correct_to_wrong=self.correct_to_wrong,
            net_correction=self.wrong_to_correct - self.correct_to_wrong,
            compliance_pct=pp(self.decisions / self.examples),
        )


def _counts(experiment: ExperimentAggregate, condition: str) -> _Counts:
    (seed,) = experiment.seeds
    pair = experiment.pair(seed, condition, DRAFT)
    run = experiment.run(seed, condition)
    return _Counts(pair.treatment_only, pair.control_only, run.parsed, run.examples)


def _condition(
    experiments: Mapping[str, ExperimentAggregate], condition: str
) -> ConditionCorrection:
    per_task = {
        task: _counts(experiments[name], condition) for task, name in HLFR_EXPERIMENTS.items()
    }
    first, *rest = per_task.values()
    pooled = sum(rest, first)
    return ConditionCorrection(
        **pooled.correction().model_dump(),
        per_task={task: counts.correction() for task, counts in per_task.items()},
    )


def hlfr(experiments: Mapping[str, ExperimentAggregate]) -> HLFR:
    return HLFR(
        conditions={condition: _condition(experiments, condition) for condition in HLFR_CONDITIONS}
    )
