"""Readouts shared by the bundled experiments. Contrasts are in percentage points; seeds are
string keys."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from kv_relay_audit.analysis.aggregate import ExperimentAggregate
from kv_relay_audit.analysis.statistics import batch_t, correctness_differences
from kv_relay_audit.report.document import BatchLevel, ByArm, BySeed, Contrast, FormatRates

ValueT = TypeVar("ValueT")


def pp(fraction: float) -> float:
    return 100.0 * fraction


def by_seed(experiment: ExperimentAggregate, value: Callable[[int], ValueT]) -> BySeed[ValueT]:
    return {str(seed): value(seed) for seed in experiment.seeds}


def accuracy_pct(experiment: ExperimentAggregate, seed: int, arm: str) -> float:
    return pp(experiment.run(seed, arm).accuracy)


def mean_accuracy_pct(experiment: ExperimentAggregate, arm: str) -> float:
    return sum(accuracy_pct(experiment, seed, arm) for seed in experiment.seeds) / len(
        experiment.seeds
    )


def seed_differences(
    experiment: ExperimentAggregate, treatment: str, control: str
) -> BySeed[float]:
    return by_seed(
        experiment,
        lambda seed: (
            accuracy_pct(experiment, seed, treatment) - accuracy_pct(experiment, seed, control)
        ),
    )


def contrast(experiment: ExperimentAggregate, treatment: str, control: str) -> Contrast:
    differences = seed_differences(experiment, treatment, control)
    return Contrast(per_seed=differences, mean=sum(differences.values()) / len(differences))


def correct(experiment: ExperimentAggregate, arms: Sequence[str]) -> ByArm[BySeed[int]]:
    return {
        arm: by_seed(experiment, lambda seed, arm=arm: experiment.run(seed, arm).correct)
        for arm in arms
    }


def format_rates(
    experiment: ExperimentAggregate, arms: Sequence[str]
) -> ByArm[BySeed[FormatRates]]:
    def rates(seed: int, arm: str) -> FormatRates:
        run = experiment.run(seed, arm)
        return FormatRates(
            correct=run.correct,
            examples=run.examples,
            parse_rate_pct=pp(run.parsed / run.examples),
            cap_hit_rate_pct=None if run.cap_hits is None else pp(run.cap_hits / run.examples),
        )

    return {arm: by_seed(experiment, lambda seed, arm=arm: rates(seed, arm)) for arm in arms}


def batch_level(
    experiment: ExperimentAggregate, treatment: str, control: str
) -> BySeed[BatchLevel]:
    def readout(seed: int) -> BatchLevel:
        result = batch_t(
            correctness_differences(experiment.run(seed, treatment), experiment.run(seed, control))
        )
        return BatchLevel(
            risk_difference=result.mean, ci95=result.ci, two_sided_p=result.two_sided_p
        )

    return by_seed(experiment, readout)
