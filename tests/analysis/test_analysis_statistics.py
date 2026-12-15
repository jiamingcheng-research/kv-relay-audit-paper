from __future__ import annotations

import numpy as np
import pytest

from kv_relay_audit.analysis.aggregate import PairCounts, RunCounts, read_aggregate
from kv_relay_audit.analysis.statistics import (
    Verdict,
    batch_t,
    bootstrap_streams,
    correctness_differences,
    hierarchical_bootstrap,
    holm,
    intersection_union_p,
    joint_max_t,
    seed_level_contrast,
    verdict,
    worst_case_parse_differences,
)
from kv_relay_audit.report.common import seed_differences
from kv_relay_audit.report.design import ALPHA, TOST_MARGIN_PP
from tests.support.paths import RESULTS


def test_holm_takes_the_running_maximum_of_the_scaled_p_values() -> None:
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})

    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_holm_caps_adjusted_p_values_at_one() -> None:
    assert holm({"a": 0.6, "b": 0.7}) == {"a": 1.0, "b": 1.0}


def test_seed_level_tost_reproduces_the_released_qwen3_14b_gsm8k_readout() -> None:
    experiment = read_aggregate(RESULTS / "aggregates/gsm8k-qwen3-14b.json")
    differences = seed_differences(experiment, "true", "deranged")
    contrast = seed_level_contrast(list(differences.values()), TOST_MARGIN_PP)

    assert contrast.ci90 == pytest.approx((-1.0456428720616364, 0.08564287206163645), abs=1e-9)
    assert contrast.tost_p == pytest.approx(0.0004713713744244313, rel=1e-6)
    assert contrast.smallest_passing_margin == pytest.approx(1.0456428720616364, abs=1e-9)


def test_the_verdict_licenses_a_difference_only_with_every_seed_on_its_side() -> None:
    consistent = seed_level_contrast([3.0, 3.2, 2.9, 3.1, 3.0], TOST_MARGIN_PP)
    negative = seed_level_contrast([-3.0, -3.2, -2.9, -3.1, -3.0], TOST_MARGIN_PP)
    mixed = seed_level_contrast([1.0, 1.0, 1.0, 1.0, -0.01], TOST_MARGIN_PP)

    assert mixed.two_sided_p < ALPHA
    assert verdict(consistent, 0.5, ALPHA) == Verdict(equivalence=False, detection="advantage")
    assert verdict(negative, 0.001, ALPHA) == Verdict(equivalence=True, detection="deficit")
    assert verdict(mixed, 0.001, ALPHA) == Verdict(equivalence=True, detection=None)
    assert verdict(mixed, 0.2, ALPHA).inconclusive


@pytest.mark.parametrize(
    "text",
    [
        "equivalence",
        "advantage",
        "deficit",
        "equivalence + advantage",
        "equivalence + deficit",
        "not established",
    ],
)
def test_a_verdict_reads_back_from_its_text(text: str) -> None:
    assert str(Verdict.parse(text)) == text


def test_a_verdict_rejects_text_it_cannot_write() -> None:
    with pytest.raises(ValueError, match="not a verdict"):
        Verdict.parse("advantage + equivalence")


def test_batch_t_gives_a_95_percent_interval_over_batches() -> None:
    result = batch_t(np.asarray([0.1, 0.3, 0.2, 0.4]))

    assert result.mean == pytest.approx(0.25)
    assert result.ci == pytest.approx((0.044574, 0.455426), abs=1e-6)
    assert result.two_sided_p == pytest.approx(0.0305, abs=1e-3)


def _run(
    arm: str,
    *,
    correct: tuple[int, ...],
    parsed_correct: tuple[int, ...],
    failures: tuple[int, ...],
) -> RunCounts:
    return RunCounts(
        seed=42,
        arm=arm,
        examples=4,
        correct=sum(correct),
        parse_passed=4 - sum(failures),
        cap_hits=sum(failures),
        donor_label_matches=None,
        batch_examples=(2, 2),
        batch_correct=correct,
        batch_parsed_correct=parsed_correct,
        batch_parse_failures=failures,
        batch_cap_hits=failures,
    )


def test_the_worst_case_parse_resolution_scores_control_failures_right() -> None:
    treatment = _run("true", correct=(2, 1), parsed_correct=(2, 1), failures=(0, 1))
    control = _run("zero", correct=(1, 0), parsed_correct=(1, 0), failures=(1, 1))

    assert correctness_differences(treatment, control).tolist() == [0.5, 0.5]
    assert worst_case_parse_differences(treatment, control).tolist() == [0.0, 0.0]


def test_the_joint_bound_is_wider_than_any_seed_alone() -> None:
    rng = np.random.default_rng(0)
    differences = {seed: rng.normal(0.8, 0.1, size=25) for seed in (42, 43, 44)}

    result = joint_max_t(differences, np.random.default_rng(1), iterations=10_000)

    single_seed_critical = 2.0638985616280205
    assert result.critical_value > single_seed_critical
    assert result.simultaneous_lower_bound == min(result.simultaneous_lower.values())
    assert set(result.simultaneous_lower) == {42, 43, 44}


def test_the_intersection_union_p_is_the_largest_seed_p() -> None:
    assert intersection_union_p([0.01, 0.2, 0.03]) == 0.2


def test_the_hierarchical_bootstrap_is_deterministic_per_stream() -> None:
    pairs = [
        PairCounts(
            seed=seed,
            treatment="true",
            control="deranged",
            both_correct=80,
            treatment_only=6 + seed % 3,
            control_only=5,
            neither_correct=9 - seed % 3,
        )
        for seed in (42, 43, 44)
    ]

    first = hierarchical_bootstrap(pairs, bootstrap_streams(42, 2)[1], iterations=2000)
    second = hierarchical_bootstrap(pairs, bootstrap_streams(42, 2)[1], iterations=2000)

    assert first == second
    lower, upper = first
    assert lower < 0.02 < upper


@pytest.mark.parametrize(
    ("difference", "two_sided", "lower", "upper"),
    [
        (-2, 0, 1, 0),
        (-1, 0, 1, 0),
        (0, 1, 0, 0),
        (0.5, 0, 0, 0),
        (1, 0, 0, 1),
        (2, 0, 0, 1),
    ],
)
def test_constant_seed_differences_use_strict_equivalence_bounds(
    difference: float, two_sided: float, lower: float, upper: float
) -> None:
    contrast = seed_level_contrast([difference] * 3, margin_pp=1)
    assert contrast.standard_error == 0
    assert contrast.ci90 == (difference, difference)
    assert contrast.two_sided_p == two_sided
    assert (contrast.tost_lower_p, contrast.tost_upper_p) == (lower, upper)


def test_constant_batches_have_no_resampling_uncertainty() -> None:
    result = joint_max_t(
        {42: np.full(5, 2.0), 43: np.full(5, -1.0)}, np.random.default_rng(0), iterations=1000
    )
    assert result.critical_value == 0
    assert result.simultaneous_lower == {42: 2.0, 43: -1.0}
