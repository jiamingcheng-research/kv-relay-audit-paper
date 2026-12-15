"""The study's design: the arms and experiments it reads, and the fixed constants of its
inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from kv_relay_audit.contracts.arms import PAPER_ARMS, Regime


def _arm(regime: Regime, name: str) -> str:
    return PAPER_ARMS[regime][name].name


TRUE = _arm("calibrated", "true_private")
DERANGED = _arm("calibrated", "constrained_deranged_private")
INTACT = _arm("calibrated", "intact_no_private")
ZERO = _arm("calibrated", "zero")
DIRECT = _arm("calibrated", "direct_text_reference")
DIRECT_TRUE = _arm("calibrated", "direct_text_true_private")
DIRECT_DERANGED = _arm("calibrated", "direct_text_deranged")
"""The factorial's informed-row arms: the receiver reads the true registry beside the
true or the deranged cache."""
REGISTRY_ARMS = (TRUE, DIRECT, INTACT, DERANGED, ZERO)
"""In the column order of the count tables."""

NATURAL_TRUE = _arm("natural", "true")
NATURAL_DERANGED = _arm("natural", "deranged")
NATURAL_ZERO = _arm("natural", "zero")
NATURAL_RANDOM = _arm("natural", "random")
NO_RELAY = _arm("natural", "no_relay")

ALPHA = 0.05
TOST_MARGIN_PP = 2.8
TIGHTER_MARGINS_PP = (0.5, 1.0, 1.5, 2.0)
MARGIN_LADDER_PP = (*TIGHTER_MARGINS_PP, TOST_MARGIN_PP)
JOINT_RESAMPLING_ITERATIONS = 100_000
JOINT_RESAMPLING_SEED = 20260719
BOOTSTRAP_ITERATIONS = 100_000
BOOTSTRAP_ROOT_SEED = 42


@dataclass(frozen=True)
class CalibratedRow:
    key: str
    label: str
    experiment: str


PRIMARY_EXPERIMENT = "receiver-necessity-qwen3-8b"
CALIBRATED_ROWS = (
    CalibratedRow("qwen3-4b", "Qwen3-4B", "receiver-necessity-qwen3-4b"),
    CalibratedRow("qwen3-8b", "Qwen3-8B", PRIMARY_EXPERIMENT),
    CalibratedRow("qwen3-14b", "Qwen3-14B", "receiver-necessity-qwen3-14b"),
    CalibratedRow("mistral-nemo", "Nemo-12B", "receiver-necessity-mistral-nemo"),
    CalibratedRow("phi4", "phi-4", "receiver-necessity-phi4"),
)
PRIMARY_ROW = "qwen3-8b"

FACTORIAL_EXPERIMENT = "receiver-necessity-factorial-qwen3-8b"
LATENT_ONLY_EXPERIMENT = "receiver-necessity-latent-only-qwen3-8b"
PROSE_EXPERIMENT = "receiver-necessity-prose-qwen3-8b"
TEST_SPLIT_EXPERIMENT = "gsm8k-test-qwen3-8b"
KVCOMM_EXPERIMENT = "kvcomm-qwen3-8b"
C2C_EXPERIMENT = "c2c-receiver-necessity"
C2C_PROSE_EXPERIMENT = "c2c-receiver-necessity-prose"
LLAMA_EXPERIMENT = "receiver-necessity-llama32-3b"
LLAMA_GENERATION_CAP = 4096
"""The token cap of the Llama experiment's receiver generation."""

HLFR_EXPERIMENTS = {"gsm8k": "hlfr-gsm8k", "arc_challenge": "hlfr-arc-challenge"}
"""Keyed by the task name the analysis reports."""

Series = Literal["qwen3", "mistral-nemo"]


@dataclass(frozen=True)
class NaturalExperiment:
    experiment: str
    backbone: str
    task: str
    family: str
    """The backbone's pre-registered Holm family."""
    series: Series


NATURAL_EXPERIMENTS = (
    NaturalExperiment("gsm8k-qwen3-4b", "Qwen3-4B", "GSM8K", "qwen3-4b", "qwen3"),
    NaturalExperiment("arc-challenge-qwen3-4b", "Qwen3-4B", "ARC-C", "qwen3-4b", "qwen3"),
    NaturalExperiment("gsm8k-qwen3-8b", "Qwen3-8B", "GSM8K", "qwen3-8b", "qwen3"),
    NaturalExperiment("arc-challenge-qwen3-8b", "Qwen3-8B", "ARC-C", "qwen3-8b", "qwen3"),
    NaturalExperiment("medqa-qwen3-8b", "Qwen3-8B", "MedQA", "qwen3-8b", "qwen3"),
    NaturalExperiment("gsm8k-qwen3-14b", "Qwen3-14B", "GSM8K", "qwen3-14b", "qwen3"),
    NaturalExperiment("arc-challenge-qwen3-14b", "Qwen3-14B", "ARC-C", "qwen3-14b", "qwen3"),
    NaturalExperiment("gsm8k-mistral-nemo", "Nemo-12B", "GSM8K", "mistral-nemo", "mistral-nemo"),
    NaturalExperiment(
        "arc-challenge-mistral-nemo", "Nemo-12B", "ARC-C", "mistral-nemo", "mistral-nemo"
    ),
)
"""In this order the experiments draw the hierarchical bootstrap's streams."""


def natural_series(series: Series) -> tuple[str, ...]:
    return tuple(spec.experiment for spec in NATURAL_EXPERIMENTS if spec.series == series)
