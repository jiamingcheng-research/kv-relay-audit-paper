"""The analysis document: one immutable model the readouts build, ``analysis.json``
writes and the tables and figures read. Field order is key order; seeds are string
keys, contrasts are in percentage points. Kept free of matplotlib so the tables need
only the core dependencies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, TypeVar

import numpy as np
from pydantic import ConfigDict, Field, PlainSerializer, PlainValidator

from kv_relay_audit.analysis.statistics import Verdict
from kv_relay_audit.contracts.base import ContractModel

ValueT = TypeVar("ValueT")

BySeed = dict[str, ValueT]
ByArm = dict[str, ValueT]


def per_seed(values: BySeed[ValueT]) -> list[ValueT]:
    """Per-seed values in seed order."""
    return [values[seed] for seed in sorted(values, key=int)]


def _absent(value: object) -> bool:
    return value is None


def _verdict(value: Any) -> Verdict:
    return value if isinstance(value, Verdict) else Verdict.parse(value)


VerdictText = Annotated[Verdict, PlainValidator(_verdict), PlainSerializer(str)]


class Document(ContractModel):
    pass


class Contrast(Document):
    per_seed: BySeed[float]
    mean: float

    @property
    def in_seed_order(self) -> list[float]:
        return per_seed(self.per_seed)

    @property
    def seed_order_mean(self) -> float:
        """The mean summed in seed order, as the figures place it; ``mean`` sums in the
        order the aggregate lists its runs."""
        return float(np.mean(self.in_seed_order))


class CalibratedReadout(Document):
    label: str
    experiment: str
    correct: ByArm[BySeed[int]]
    true_minus_deranged: Contrast
    true_minus_intact: Contrast
    intact_minus_zero: Contrast
    true_minus_zero: Contrast


class DonorConsistency(Document):
    matches: int | None
    """None where the ledger records no donor label."""
    examples: int


class Calibrated(Document):
    rows: dict[str, CalibratedReadout]
    donor_consistency: ByArm[BySeed[DonorConsistency]]


class BatchLevel(Document):
    """The mean of a seed's batch-level paired risk differences (a proportion), its 95%
    one-sample t interval over batches and the two-sided p."""

    risk_difference: float
    ci95: tuple[float, float]
    two_sided_p: float


class Factorial(Document):
    correct: ByArm[BySeed[int]]
    uninformed_true_minus_intact: BySeed[BatchLevel]
    uninformed_true_minus_deranged: BySeed[BatchLevel]
    informed_true_minus_intact: BySeed[BatchLevel]
    informed_true_minus_deranged: BySeed[BatchLevel]


class FormatRates(Document):
    correct: int
    examples: int
    parse_rate_pct: float
    cap_hit_rate_pct: float | None


class LatentOnly(Document):
    per_seed: ByArm[BySeed[FormatRates]]
    pooled_accuracy_pct: ByArm[float]
    pooled_parse_rate_pct: ByArm[float]


class SimultaneousBound(Document):
    simultaneous_lower_bound: float
    per_seed: BySeed[float]


class SimultaneousBounds(Document):
    observed: SimultaneousBound
    worst_case_parse: SimultaneousBound


class Prose(Document):
    per_seed: ByArm[BySeed[FormatRates]]
    simultaneous_lower_bounds: dict[str, SimultaneousBounds]
    deranged_correct_among_parsed_pct: BySeed[float]

    def count_contrast(self, treatment: str, control: str) -> Contrast:
        """Per seed, the difference of correct counts over the examples."""
        differences = {
            seed: 100 * (rates.correct - self.per_seed[control][seed].correct) / rates.examples
            for seed, rates in sorted(
                self.per_seed[treatment].items(), key=lambda item: int(item[0])
            )
        }
        return Contrast(per_seed=differences, mean=float(np.mean(list(differences.values()))))


class SeedLevelReadout(Document):
    per_seed: tuple[float, ...]
    """In seed order."""
    mean: float
    standard_error: float
    ci90: tuple[float, float]
    two_sided_p: float
    tost_p: float
    smallest_passing_margin: float
    all_positive: bool


class NaturalReadout(Document):
    backbone: str
    task: str
    seeds: tuple[int, ...]
    accuracy_pct: ByArm[BySeed[float]]
    mean_accuracy_pct: ByArm[float]
    correct: ByArm[BySeed[int]]
    true_minus_deranged: SeedLevelReadout
    true_minus_zero_mean: float
    true_minus_random_mean: float
    random_correct_max: int
    random_correct_total: int
    no_relay_minus_zero: SeedLevelReadout | None = Field(default=None, exclude_if=_absent)
    """This and the next two only where the experiment ran the receiver alone."""
    true_minus_no_relay: SeedLevelReadout | None = Field(default=None, exclude_if=_absent)
    deranged_minus_no_relay_mean: float | None = Field(default=None, exclude_if=_absent)
    parse_failures_total: ByArm[int] | None = Field(default=None, exclude_if=_absent)
    """Only where every run records parse outcomes."""
    holm_tost_p: float
    verdict: VerdictText
    bootstrap_ci95: tuple[float, float]

    @property
    def label(self) -> str:
        """``Qwen3-8B GSM8K`` -> ``8B GSM8K``."""
        return f"{short_label(self.backbone)} {self.task}"

    @property
    def runs_alone(self) -> bool:
        return self.no_relay_minus_zero is not None

    def mean_difference(self, treatment: str, control: str) -> float:
        return self.mean_accuracy_pct[treatment] - self.mean_accuracy_pct[control]


class Natural(Document):
    experiments: dict[str, NaturalReadout]
    qwen3_pooled_holm_tost_p: dict[str, float]
    qwen3_margin_ladder: dict[str, int]
    """Keyed by the margin's text: how many pooled experiments pass below it."""

    def select(self, names: Sequence[str]) -> list[NaturalReadout]:
        return [self.experiments[name] for name in names]

    @property
    def run_alone(self) -> dict[str, NaturalReadout]:
        """The experiments that also ran the receiver alone."""
        return {name: readout for name, readout in self.experiments.items() if readout.runs_alone}


class GSM8KTestSplit(Document):
    accuracy_pct: ByArm[BySeed[float]]
    true_minus_deranged: Contrast


class DeliveredChannel(Document):
    correct: ByArm[BySeed[int]]
    true_minus_deranged: Contrast
    true_minus_intact: Contrast
    true_minus_zero: Contrast


class C2CProse(Document):
    per_seed: ByArm[BySeed[FormatRates]]
    contrasts: dict[str, BySeed[BatchLevel]]
    true_minus_intact_intersection_union_p: float
    secondary_holm_p: dict[str, float]


class Llama(Document):
    arm: str
    examples: int
    correct: int
    parse_passed: int | None
    cap_hits: int | None


class Correction(Document):
    """Examples the editor flipped wrong-to-correct and correct-to-wrong relative to the
    shared drafts, their difference, and the share of outputs carrying a decision."""

    wrong_to_correct: int
    correct_to_wrong: int
    net_correction: int
    compliance_pct: float


class ConditionCorrection(Correction):
    per_task: dict[str, Correction]


class HLFR(Document):
    conditions: dict[str, ConditionCorrection]


class Analysis(Document):
    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)

    calibrated: Calibrated
    factorial: Factorial
    latent_only: LatentOnly
    prose: Prose
    natural: Natural
    test_split: GSM8KTestSplit
    kvcomm: DeliveredChannel
    c2c: DeliveredChannel
    c2c_prose: C2CProse
    llama: Llama
    hlfr: HLFR = Field(alias="bolt_on")
    gold_collisions: dict[str, int]


def short_label(backbone: str) -> str:
    """``Qwen3-8B`` -> ``8B``, ``Nemo-12B`` -> ``Nemo``."""
    return "Nemo" if backbone.startswith("Nemo") else backbone.removeprefix("Qwen3-")
