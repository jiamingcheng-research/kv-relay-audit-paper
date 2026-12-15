from __future__ import annotations

from dataclasses import dataclass

import pytest
from pydantic import ValidationError

from kv_relay_audit.contracts.arms import PAPER_ARMS, Regime
from kv_relay_audit.contracts.donors import (
    DonorAssignment,
    DonorMetadata,
    cyclic_donors,
    donors_from_metadata,
)


def test_cyclic_donors_take_the_next_example() -> None:
    assert cyclic_donors(4).sources == (1, 2, 3, 0)


@pytest.mark.parametrize(
    ("sources", "message"),
    [((0,), "at least two"), ((1, 1, 0), "complete permutation"), ((1, 0, 2), "fixed points")],
)
def test_donor_assignment_must_be_a_derangement(sources: tuple[int, ...], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        DonorAssignment(sources=sources)


@dataclass(frozen=True)
class _Record:
    example_id: str
    metadata: DonorMetadata


def _record(example_id: str, row: int, donor_row: int, donor_id: str) -> _Record:
    return _Record(
        example_id=example_id,
        metadata=DonorMetadata(
            batch_offset=row, donor_batch_offset=donor_row, donor_example_id=donor_id
        ),
    )


def test_donors_from_metadata_read_the_recorded_donor() -> None:
    items = [_record("a", 0, 2, "c"), _record("b", 1, 0, "a"), _record("c", 2, 1, "b")]
    assert donors_from_metadata(items).sources == (2, 0, 1)
    with pytest.raises(ValueError, match="names a donor outside its batch row"):
        donors_from_metadata([_record("a", 0, 1, "c"), _record("b", 1, 0, "a")])
    with pytest.raises(ValueError, match="not its batch_offset"):
        donors_from_metadata([_record("a", 1, 1, "b"), _record("b", 0, 0, "a")])


PAPER_RUN_ARMS = {
    "true_private": ("true_private", "true", None),
    "constrained_deranged_private": ("true_private", "deranged", None),
    "intact_no_private": ("intact_no_private", "true", None),
    "zero": ("true_private", "zero", None),
    "direct_text_reference": ("intact_no_private", "true", "true_private"),
    "direct_text_true_private": ("true_private", "true", "true_private"),
    "direct_text_deranged": ("true_private", "deranged", "true_private"),
}
NATURAL_RUN_ARMS = {
    "true": (None, "true", None),
    "deranged": (None, "deranged", None),
    "zero": (None, "zero", None),
    "random": (None, "random", None),
    "no_relay": (None, None, None),
}


@pytest.mark.parametrize(
    ("regime", "expected"), [("calibrated", PAPER_RUN_ARMS), ("natural", NATURAL_RUN_ARMS)]
)
def test_paper_arms_match_the_paper_run_contract(
    regime: Regime, expected: dict[str, tuple[str | None, str | None, str]]
) -> None:
    arms = PAPER_ARMS[regime]
    assert {
        name: (
            arm.sender_source,
            arm.transform,
            arm.receiver_access,
        )
        for name, arm in arms.items()
    } == expected
