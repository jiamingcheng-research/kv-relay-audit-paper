"""Readouts of the natural-regime experiments: seed-level TOST with Holm within each
backbone's family, the hierarchical bootstrap, the receiver-only placement and the
GSM8K test-split companion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from kv_relay_audit.analysis.aggregate import ExperimentAggregate
from kv_relay_audit.analysis.statistics import (
    SeedLevelContrast,
    bootstrap_streams,
    hierarchical_bootstrap,
    holm,
    seed_level_contrast,
    verdict,
)
from kv_relay_audit.report.common import (
    accuracy_pct,
    by_seed,
    contrast,
    correct,
    mean_accuracy_pct,
    pp,
    seed_differences,
)
from kv_relay_audit.report.design import (
    ALPHA,
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_ROOT_SEED,
    MARGIN_LADDER_PP,
    NATURAL_DERANGED,
    NATURAL_EXPERIMENTS,
    NATURAL_RANDOM,
    NATURAL_TRUE,
    NATURAL_ZERO,
    NO_RELAY,
    TOST_MARGIN_PP,
    NaturalExperiment,
    natural_series,
)
from kv_relay_audit.report.document import (
    ByArm,
    BySeed,
    GSM8KTestSplit,
    Natural,
    NaturalReadout,
    SeedLevelReadout,
)


def _seed_level(experiment: ExperimentAggregate, treatment: str, control: str) -> SeedLevelContrast:
    differences = seed_differences(experiment, treatment, control)
    return seed_level_contrast(list(differences.values()), TOST_MARGIN_PP)


def _readout(contrast: SeedLevelContrast) -> SeedLevelReadout:
    return SeedLevelReadout(
        per_seed=contrast.per_seed,
        mean=contrast.mean,
        standard_error=contrast.standard_error,
        ci90=contrast.ci90,
        two_sided_p=contrast.two_sided_p,
        tost_p=contrast.tost_p,
        smallest_passing_margin=contrast.smallest_passing_margin,
        all_positive=contrast.all_positive,
    )


def _accuracy_pct(experiment: ExperimentAggregate, arms: Sequence[str]) -> ByArm[BySeed[float]]:
    return {
        arm: by_seed(experiment, lambda seed, arm=arm: accuracy_pct(experiment, seed, arm))
        for arm in arms
    }


def _random_correct(experiment: ExperimentAggregate) -> list[int]:
    return [experiment.run(seed, NATURAL_RANDOM).correct for seed in experiment.seeds]


def _parse_failures_total(experiment: ExperimentAggregate, arms: Sequence[str]) -> ByArm[int]:
    return {
        arm: sum(
            experiment.run(seed, arm).examples - experiment.run(seed, arm).parsed
            for seed in experiment.seeds
        )
        for arm in arms
    }


def _bootstrap_ci95(
    experiment: ExperimentAggregate, rng: np.random.Generator
) -> tuple[float, float]:
    lower, upper = hierarchical_bootstrap(
        [experiment.pair(seed, NATURAL_TRUE, NATURAL_DERANGED) for seed in experiment.seeds],
        rng,
        BOOTSTRAP_ITERATIONS,
    )
    return pp(lower), pp(upper)


def _experiment(
    spec: NaturalExperiment,
    experiment: ExperimentAggregate,
    true_minus_deranged: SeedLevelContrast,
    holm_tost_p: float,
    rng: np.random.Generator,
) -> NaturalReadout:
    arms = tuple(dict.fromkeys(run.arm for run in experiment.runs))
    runs_alone = NO_RELAY in arms
    records_parses = all(run.parse_passed is not None for run in experiment.runs)
    return NaturalReadout(
        backbone=spec.backbone,
        task=spec.task,
        seeds=experiment.seeds,
        accuracy_pct=_accuracy_pct(experiment, arms),
        mean_accuracy_pct={arm: mean_accuracy_pct(experiment, arm) for arm in arms},
        correct=correct(experiment, arms),
        true_minus_deranged=_readout(true_minus_deranged),
        true_minus_zero_mean=mean_accuracy_pct(experiment, NATURAL_TRUE)
        - mean_accuracy_pct(experiment, NATURAL_ZERO),
        true_minus_random_mean=mean_accuracy_pct(experiment, NATURAL_TRUE)
        - mean_accuracy_pct(experiment, NATURAL_RANDOM),
        random_correct_max=max(_random_correct(experiment)),
        random_correct_total=sum(_random_correct(experiment)),
        no_relay_minus_zero=(
            _readout(_seed_level(experiment, NO_RELAY, NATURAL_ZERO)) if runs_alone else None
        ),
        true_minus_no_relay=(
            _readout(_seed_level(experiment, NATURAL_TRUE, NO_RELAY)) if runs_alone else None
        ),
        deranged_minus_no_relay_mean=(
            mean_accuracy_pct(experiment, NATURAL_DERANGED)
            - mean_accuracy_pct(experiment, NO_RELAY)
            if runs_alone
            else None
        ),
        parse_failures_total=_parse_failures_total(experiment, arms) if records_parses else None,
        holm_tost_p=holm_tost_p,
        verdict=verdict(true_minus_deranged, holm_tost_p, ALPHA),
        bootstrap_ci95=_bootstrap_ci95(experiment, rng),
    )


def _holm_within_families(contrasts: Mapping[str, SeedLevelContrast]) -> dict[str, float]:
    families = dict.fromkeys(spec.family for spec in NATURAL_EXPERIMENTS)
    return {
        experiment: adjusted
        for family in families
        for experiment, adjusted in holm(
            {
                spec.experiment: contrasts[spec.experiment].tost_p
                for spec in NATURAL_EXPERIMENTS
                if spec.family == family
            }
        ).items()
    }


def natural(experiments: Mapping[str, ExperimentAggregate]) -> Natural:
    contrasts = {
        spec.experiment: _seed_level(experiments[spec.experiment], NATURAL_TRUE, NATURAL_DERANGED)
        for spec in NATURAL_EXPERIMENTS
    }
    holm_tost_p = _holm_within_families(contrasts)
    streams = bootstrap_streams(BOOTSTRAP_ROOT_SEED, len(NATURAL_EXPERIMENTS))
    qwen3 = natural_series("qwen3")
    return Natural(
        experiments={
            spec.experiment: _experiment(
                spec,
                experiments[spec.experiment],
                contrasts[spec.experiment],
                holm_tost_p[spec.experiment],
                rng,
            )
            for spec, rng in zip(NATURAL_EXPERIMENTS, streams, strict=True)
        },
        qwen3_pooled_holm_tost_p=holm(
            {experiment: contrasts[experiment].tost_p for experiment in qwen3}
        ),
        qwen3_margin_ladder={
            str(margin): sum(
                contrasts[experiment].smallest_passing_margin < margin for experiment in qwen3
            )
            for margin in MARGIN_LADDER_PP
        },
    )


def gsm8k_test_split(experiment: ExperimentAggregate) -> GSM8KTestSplit:
    return GSM8KTestSplit(
        accuracy_pct=_accuracy_pct(experiment, (NATURAL_TRUE, NATURAL_DERANGED)),
        true_minus_deranged=contrast(experiment, NATURAL_TRUE, NATURAL_DERANGED),
    )
