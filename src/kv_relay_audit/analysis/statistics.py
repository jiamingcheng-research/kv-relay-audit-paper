"""Seed-level and batch-level inference procedures.

Seed level (natural regime): each arm-seed's accuracy is one observation; the
true-minus-deranged contrast gets an unadjusted 90% t interval over seeds, a
two-sided t test, and TOST at a fixed margin, Holm-adjusted within a family.

Batch level (receiver-necessity experiments): each seed's contrast is the mean of its
25 batch-level paired risk differences, with a one-sample t interval and test
over batches and a studentized max-statistic joint resampling across seeds.

Hierarchical bootstrap (natural regime, descriptive): seeds with replacement,
then the paired example outcomes with replacement within each drawn seed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t

from kv_relay_audit.analysis.aggregate import PairCounts, RunCounts


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values: the running maximum of min(1, (m - i) p_(i))."""
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    running_maximum = 0.0
    for rank, (name, p_value) in enumerate(ordered):
        running_maximum = max(running_maximum, min(1.0, (len(ordered) - rank) * p_value))
        adjusted[name] = running_maximum
    return adjusted


@dataclass(frozen=True)
class SeedLevelContrast:
    """A contrast in percentage points with one observation per seed."""

    per_seed: tuple[float, ...]
    mean: float
    standard_error: float
    ci90: tuple[float, float]
    two_sided_p: float
    tost_lower_p: float
    tost_upper_p: float

    @property
    def tost_p(self) -> float:
        return max(self.tost_lower_p, self.tost_upper_p)

    @property
    def all_positive(self) -> bool:
        return all(value > 0 for value in self.per_seed)

    @property
    def all_negative(self) -> bool:
        return all(value < 0 for value in self.per_seed)

    @property
    def smallest_passing_margin(self) -> float:
        """The smallest symmetric margin at which TOST at level 0.05 passes."""
        return max(abs(bound) for bound in self.ci90)


@dataclass(frozen=True)
class OneSampleT:
    """A one-sample t interval and two-sided test of a mean against zero."""

    mean: float
    standard_error: float
    df: int
    ci: tuple[float, float]
    two_sided_p: float


def one_sample_t(values: NDArray[np.float64], confidence: float) -> OneSampleT:
    df = values.size - 1
    mean = float(values.mean())
    standard_error = float(values.std(ddof=1)) / sqrt(values.size)
    critical = float(t.ppf(1.0 - (1.0 - confidence) / 2.0, df))
    if standard_error == 0.0:
        two_sided_p = 1.0 if mean == 0.0 else 0.0
    else:
        two_sided_p = float(2.0 * t.sf(abs(mean / standard_error), df))
    return OneSampleT(
        mean=mean,
        standard_error=standard_error,
        df=df,
        ci=(mean - critical * standard_error, mean + critical * standard_error),
        two_sided_p=two_sided_p,
    )


def seed_level_contrast(per_seed_pp: Sequence[float], margin_pp: float) -> SeedLevelContrast:
    values = np.asarray(per_seed_pp, dtype=np.float64)
    test = one_sample_t(values, confidence=0.90)
    mean, standard_error = test.mean, test.standard_error
    if standard_error == 0.0:
        lower_p = 0.0 if mean > -margin_pp else 1.0
        upper_p = 0.0 if mean < margin_pp else 1.0
    else:
        lower_p = float(t.sf((mean + margin_pp) / standard_error, test.df))
        upper_p = float(t.cdf((mean - margin_pp) / standard_error, test.df))
    return SeedLevelContrast(
        per_seed=tuple(float(value) for value in values),
        mean=mean,
        standard_error=standard_error,
        ci90=test.ci,
        two_sided_p=test.two_sided_p,
        tost_lower_p=lower_p,
        tost_upper_p=upper_p,
    )


Detection = Literal["advantage", "deficit"]
NOT_ESTABLISHED = "not established"


@dataclass(frozen=True)
class Verdict:
    """The licensed reading of a seed-level contrast: equivalence, a detected advantage
    or deficit, both, or neither. Its text joins the branches with `` + ``."""

    equivalence: bool
    detection: Detection | None

    @property
    def branches(self) -> tuple[str, ...]:
        equivalence = ("equivalence",) if self.equivalence else ()
        return equivalence if self.detection is None else (*equivalence, self.detection)

    @property
    def inconclusive(self) -> bool:
        """No branch holds: neither equivalence nor a detected difference."""
        return not self.branches

    def __str__(self) -> str:
        return NOT_ESTABLISHED if self.inconclusive else " + ".join(self.branches)

    @classmethod
    def parse(cls, text: str) -> Verdict:
        for candidate in _VERDICTS:
            if str(candidate) == text:
                return candidate
        raise ValueError(f"not a verdict: {text!r}")


_VERDICTS = tuple(
    Verdict(equivalence=equivalence, detection=detection)
    for equivalence in (True, False)
    for detection in ("advantage", "deficit", None)
)


def verdict(contrast: SeedLevelContrast, holm_tost_p: float, alpha: float) -> Verdict:
    """Equivalence when the Holm-adjusted TOST rejects, plus a detected advantage (or
    deficit) when the two-sided test rejects with every seed on one side."""
    detection: Detection | None = None
    if contrast.two_sided_p < alpha and contrast.all_positive:
        detection = "advantage"
    elif contrast.two_sided_p < alpha and contrast.all_negative:
        detection = "deficit"
    return Verdict(equivalence=holm_tost_p < alpha, detection=detection)


def batch_differences(
    treatment: Sequence[int], control: Sequence[int], batch_examples: Sequence[int]
) -> NDArray[np.float64]:
    """Per-batch paired risk differences from per-batch counts of one outcome."""
    return (np.asarray(treatment) - np.asarray(control)) / np.asarray(batch_examples)


def batch_t(differences: NDArray[np.float64]) -> OneSampleT:
    """The 95% interval and two-sided test over batch-level paired risk differences."""
    return one_sample_t(differences, confidence=0.95)


def correctness_differences(treatment: RunCounts, control: RunCounts) -> NDArray[np.float64]:
    _require_same_batches(treatment, control)
    return batch_differences(
        treatment.batch_correct, control.batch_correct, treatment.batch_examples
    )


def worst_case_parse_differences(treatment: RunCounts, control: RunCounts) -> NDArray[np.float64]:
    """Treatment parse failures scored wrong, control parse failures scored right."""
    _require_same_batches(treatment, control)
    if (
        treatment.batch_parsed_correct is None
        or control.batch_parsed_correct is None
        or control.batch_parse_failures is None
    ):
        raise ValueError("worst-case parse resolution needs recorded parse outcomes")
    control_scored = np.asarray(control.batch_parsed_correct) + np.asarray(
        control.batch_parse_failures
    )
    return batch_differences(
        treatment.batch_parsed_correct, control_scored.tolist(), treatment.batch_examples
    )


def _require_same_batches(treatment: RunCounts, control: RunCounts) -> None:
    if treatment.batch_examples != control.batch_examples:
        raise ValueError(f"{treatment.arm} and {control.arm} have different batches")


@dataclass(frozen=True)
class JointMaxT:
    critical_value: float
    simultaneous_lower: dict[int, float]

    @property
    def simultaneous_lower_bound(self) -> float:
        return min(self.simultaneous_lower.values())


def joint_max_t(
    differences_by_seed: Mapping[int, NDArray[np.float64]],
    rng: np.random.Generator,
    iterations: int,
) -> JointMaxT:
    """Studentized max-statistic joint resampling over batches with the batch indices
    shared across seeds; the 95% familywise critical value bounds every seed at once."""
    seeds = tuple(sorted(differences_by_seed))
    matrix = np.asarray([differences_by_seed[seed] for seed in seeds], dtype=np.float64)
    batch_count = matrix.shape[1]
    observed = matrix.mean(axis=1)
    standard_errors = matrix.std(axis=1, ddof=1) / sqrt(batch_count)
    sampled = rng.integers(0, batch_count, size=(iterations, batch_count))
    resampled_centered_means = (matrix - observed[:, None])[:, sampled].mean(axis=2)
    studentized = np.divide(
        resampled_centered_means,
        standard_errors[:, None],
        out=np.zeros_like(resampled_centered_means),
        where=standard_errors[:, None] > 0.0,
    )
    critical = float(np.quantile(np.max(np.abs(studentized), axis=0), 0.95, method="inverted_cdf"))
    return JointMaxT(
        critical_value=critical,
        simultaneous_lower={
            seed: float(observed[index] - critical * standard_errors[index])
            for index, seed in enumerate(seeds)
        },
    )


def intersection_union_p(per_seed_p: Sequence[float]) -> float:
    """Every seed must reject: the intersection-union p-value is the largest seed p."""
    return max(per_seed_p)


def bootstrap_streams(root_seed: int, experiment_count: int) -> list[np.random.Generator]:
    """One independent stream per experiment, in the order the experiments are listed."""
    return [
        np.random.default_rng(sequence)
        for sequence in np.random.SeedSequence(root_seed).spawn(experiment_count)
    ]


def hierarchical_bootstrap(
    pairs: Sequence[PairCounts], rng: np.random.Generator, iterations: int
) -> tuple[float, float]:
    """95% percentile interval (linear) of the mean seed-level paired contrast.

    Each drawn seed contributes a multinomial draw of its examples from its own
    {-1, 0, +1} paired-difference distribution, which for the mean is the same as
    resampling its paired example outcomes individually."""
    seed_count = len(pairs)
    example_count = pairs[0].examples
    if any(pair.examples != example_count for pair in pairs):
        raise ValueError("the hierarchical bootstrap needs the same example count per seed")
    probabilities = np.asarray(
        [
            [
                pair.control_only / example_count,
                (pair.both_correct + pair.neither_correct) / example_count,
                pair.treatment_only / example_count,
            ]
            for pair in pairs
        ],
        dtype=np.float64,
    )
    selected_seeds = rng.integers(0, seed_count, size=(iterations, seed_count))
    selected_seed_means = np.empty((iterations, seed_count), dtype=np.float64)
    for draw_position in range(seed_count):
        selected_at_position = selected_seeds[:, draw_position]
        for seed_index in range(seed_count):
            rows = np.flatnonzero(selected_at_position == seed_index)
            if rows.size == 0:
                continue
            outcome_counts = rng.multinomial(
                example_count, probabilities[seed_index], size=rows.size
            )
            selected_seed_means[rows, draw_position] = (
                outcome_counts[:, 2] - outcome_counts[:, 0]
            ) / example_count
    lower, upper = np.percentile(selected_seed_means.mean(axis=1), (2.5, 97.5), method="linear")
    return float(lower), float(upper)
