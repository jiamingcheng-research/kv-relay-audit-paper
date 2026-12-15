from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from kv_relay_audit.analysis.aggregate import aggregate
from kv_relay_audit.analysis.outcomes import Outcome


def _outcome(
    arm: str, index: int, *, correct: bool, parsed: bool = True, prediction: str | None = "A"
) -> Outcome:
    return Outcome(
        model="Qwen/Qwen3-8B",
        seed=42,
        arm=arm,
        example_id=f"example-{index}",
        batch_index=index // 2,
        correct=correct,
        parse_passed=parsed,
        cap_hit=not parsed,
        prediction=prediction if parsed else None,
        donor_label="A",
    )


TREATMENT = (
    _outcome("true", 0, correct=True),
    _outcome("true", 1, correct=True),
    _outcome("true", 2, correct=False, parsed=False),
    _outcome("true", 3, correct=True),
)
CONTROL = (
    _outcome("zero", 0, correct=True),
    _outcome("zero", 1, correct=False, parsed=False),
    _outcome("zero", 2, correct=False, prediction="B"),
    _outcome("zero", 3, correct=False, parsed=False),
)


def _experiment(outcomes: tuple[Outcome, ...]):
    return aggregate("experiment", "kv-relay-audit", [Path("a/x.jsonl")], outcomes)


def test_runs_carry_whole_run_and_per_batch_counts() -> None:
    experiment = _experiment(TREATMENT + CONTROL)

    treatment = experiment.run(42, "true")
    control = experiment.run(42, "zero")
    assert (treatment.examples, treatment.correct, treatment.parse_passed) == (4, 3, 3)
    assert (treatment.cap_hits, treatment.donor_label_matches) == (1, 3)
    assert treatment.batch_correct == (2, 1)
    assert control.batch_parse_failures == (1, 1)
    assert control.batch_parsed_correct == (1, 0)
    assert control.donor_label_matches == 1


def test_the_paired_table_counts_shared_examples_either_way_round() -> None:
    experiment = _experiment(TREATMENT + CONTROL)

    pair = experiment.pair(42, "true", "zero")
    assert (pair.both_correct, pair.treatment_only, pair.control_only) == (1, 2, 0)
    assert pair.neither_correct == 1
    assert experiment.pair(42, "zero", "true") == pair.swapped()


def test_a_run_with_parse_outcomes_for_some_examples_only_is_rejected() -> None:
    partial = (*TREATMENT[:3], replace(TREATMENT[3], parse_passed=None))

    with pytest.raises(ValueError, match="some examples of a run but not all"):
        _experiment(partial)


def test_a_run_with_a_missing_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="not contiguous"):
        _experiment(TREATMENT[2:])


def test_ledgers_of_different_models_are_rejected() -> None:
    other_model = tuple(replace(outcome, model="Qwen/Qwen3-4B") for outcome in CONTROL)

    with pytest.raises(ValueError, match="different models"):
        _experiment(TREATMENT + other_model)


def test_arms_covering_different_examples_are_rejected() -> None:
    with pytest.raises(ValueError, match="cover different examples"):
        _experiment(TREATMENT + CONTROL[:2])


def test_sources_are_relative_to_the_directory_the_ledgers_share() -> None:
    experiment = aggregate(
        "experiment",
        "kv-relay-audit",
        [Path("root/run-a/seed42.jsonl"), Path("root/run-b/seed42.jsonl")],
        TREATMENT,
    )

    assert experiment.sources == ("run-a/seed42.jsonl", "run-b/seed42.jsonl")
