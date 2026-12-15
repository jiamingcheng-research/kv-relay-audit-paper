"""Readouts of the receiver-necessity experiments: the calibrated registry across backbones,
the factorial, the latent-only interface, the prose surface, and the C2C, KVComm and
Llama experiments on the same construction."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray

from kv_relay_audit.analysis.aggregate import ExperimentAggregate, RunCounts
from kv_relay_audit.analysis.statistics import (
    correctness_differences,
    holm,
    intersection_union_p,
    joint_max_t,
    worst_case_parse_differences,
)
from kv_relay_audit.report.common import (
    batch_level,
    by_seed,
    contrast,
    correct,
    format_rates,
    pp,
)
from kv_relay_audit.report.design import (
    CALIBRATED_ROWS,
    DERANGED,
    DIRECT,
    DIRECT_DERANGED,
    DIRECT_TRUE,
    INTACT,
    JOINT_RESAMPLING_ITERATIONS,
    JOINT_RESAMPLING_SEED,
    PRIMARY_EXPERIMENT,
    REGISTRY_ARMS,
    TRUE,
    ZERO,
    CalibratedRow,
)
from kv_relay_audit.report.document import (
    C2CProse,
    Calibrated,
    CalibratedReadout,
    DeliveredChannel,
    DonorConsistency,
    Factorial,
    LatentOnly,
    Llama,
    Prose,
    SimultaneousBound,
    SimultaneousBounds,
)

Differences = Callable[[RunCounts, RunCounts], NDArray[np.float64]]


def _calibrated_row(row: CalibratedRow, experiment: ExperimentAggregate) -> CalibratedReadout:
    return CalibratedReadout(
        label=row.label,
        experiment=row.experiment,
        correct=correct(experiment, REGISTRY_ARMS),
        true_minus_deranged=contrast(experiment, TRUE, DERANGED),
        true_minus_intact=contrast(experiment, TRUE, INTACT),
        intact_minus_zero=contrast(experiment, INTACT, ZERO),
        true_minus_zero=contrast(experiment, TRUE, ZERO),
    )


def _donor_consistency(experiment: ExperimentAggregate, arm: str, seed: int) -> DonorConsistency:
    run = experiment.run(seed, arm)
    return DonorConsistency(matches=run.donor_label_matches, examples=run.examples)


def calibrated(experiments: Mapping[str, ExperimentAggregate]) -> Calibrated:
    primary = experiments[PRIMARY_EXPERIMENT]
    return Calibrated(
        rows={
            row.key: _calibrated_row(row, experiments[row.experiment]) for row in CALIBRATED_ROWS
        },
        donor_consistency={
            arm: by_seed(primary, lambda seed, arm=arm: _donor_consistency(primary, arm, seed))
            for arm in (DERANGED, INTACT)
        },
    )


def factorial(experiment: ExperimentAggregate) -> Factorial:
    return Factorial(
        correct=correct(experiment, (TRUE, INTACT, DERANGED, DIRECT_TRUE, DIRECT, DIRECT_DERANGED)),
        uninformed_true_minus_intact=batch_level(experiment, TRUE, INTACT),
        uninformed_true_minus_deranged=batch_level(experiment, TRUE, DERANGED),
        informed_true_minus_intact=batch_level(experiment, DIRECT_TRUE, DIRECT),
        informed_true_minus_deranged=batch_level(experiment, DIRECT_TRUE, DIRECT_DERANGED),
    )


def latent_only(experiment: ExperimentAggregate) -> LatentOnly:
    arms = (TRUE, DERANGED, INTACT, ZERO, DIRECT)

    def pooled(arm: str, count: Callable[[RunCounts], int]) -> float:
        runs = [experiment.run(seed, arm) for seed in experiment.seeds]
        return pp(sum(count(run) for run in runs) / sum(run.examples for run in runs))

    return LatentOnly(
        per_seed=format_rates(experiment, arms),
        pooled_accuracy_pct={arm: pooled(arm, lambda run: run.correct) for arm in arms},
        pooled_parse_rate_pct={arm: pooled(arm, lambda run: run.parsed) for arm in arms},
    )


def _simultaneous_bound(
    experiment: ExperimentAggregate, treatment: str, control: str, differences: Differences
) -> SimultaneousBound:
    result = joint_max_t(
        {
            seed: differences(experiment.run(seed, treatment), experiment.run(seed, control))
            for seed in experiment.seeds
        },
        np.random.default_rng(JOINT_RESAMPLING_SEED),
        JOINT_RESAMPLING_ITERATIONS,
    )
    return SimultaneousBound(
        simultaneous_lower_bound=result.simultaneous_lower_bound,
        per_seed={str(seed): lower for seed, lower in result.simultaneous_lower.items()},
    )


def _simultaneous_bounds(
    experiment: ExperimentAggregate, treatment: str, control: str
) -> SimultaneousBounds:
    return SimultaneousBounds(
        observed=_simultaneous_bound(experiment, treatment, control, correctness_differences),
        worst_case_parse=_simultaneous_bound(
            experiment, treatment, control, worst_case_parse_differences
        ),
    )


def prose(experiment: ExperimentAggregate) -> Prose:
    def deranged_correct_among_parsed(seed: int) -> float:
        run = experiment.run(seed, DERANGED)
        return pp(run.correct / run.parsed)

    return Prose(
        per_seed=format_rates(experiment, REGISTRY_ARMS),
        simultaneous_lower_bounds={
            name: _simultaneous_bounds(experiment, TRUE, control)
            for name, control in (
                ("true_minus_intact", INTACT),
                ("true_minus_deranged", DERANGED),
                ("true_minus_zero", ZERO),
            )
        },
        deranged_correct_among_parsed_pct=by_seed(experiment, deranged_correct_among_parsed),
    )


def delivered_channel(experiment: ExperimentAggregate) -> DeliveredChannel:
    return DeliveredChannel(
        correct=correct(experiment, REGISTRY_ARMS),
        true_minus_deranged=contrast(experiment, TRUE, DERANGED),
        true_minus_intact=contrast(experiment, TRUE, INTACT),
        true_minus_zero=contrast(experiment, TRUE, ZERO),
    )


C2C_PROSE_PRIMARY = "true_minus_intact"
C2C_PROSE_CONTRASTS = {
    C2C_PROSE_PRIMARY: (TRUE, INTACT),
    "true_minus_deranged": (TRUE, DERANGED),
    "true_minus_zero": (TRUE, ZERO),
    "deranged_minus_intact": (DERANGED, INTACT),
    "intact_minus_zero": (INTACT, ZERO),
    "direct_text_minus_intact": (DIRECT, INTACT),
}
"""The C2C prose experiment's primary contrast, then its secondary Holm family."""


def c2c_prose(experiment: ExperimentAggregate) -> C2CProse:
    contrasts = {name: batch_level(experiment, *arms) for name, arms in C2C_PROSE_CONTRASTS.items()}
    replication = {
        name: intersection_union_p([readout.two_sided_p for readout in seeds.values()])
        for name, seeds in contrasts.items()
    }
    return C2CProse(
        per_seed=format_rates(experiment, (TRUE, DERANGED, INTACT, ZERO, DIRECT)),
        contrasts=contrasts,
        true_minus_intact_intersection_union_p=replication[C2C_PROSE_PRIMARY],
        secondary_holm_p=holm(
            {name: p for name, p in replication.items() if name != C2C_PROSE_PRIMARY}
        ),
    )


def llama(experiment: ExperimentAggregate) -> Llama:
    (run,) = experiment.runs
    return Llama(
        arm=run.arm,
        examples=run.examples,
        correct=run.correct,
        parse_passed=run.parse_passed,
        cap_hits=run.cap_hits,
    )
