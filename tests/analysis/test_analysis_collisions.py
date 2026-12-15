from __future__ import annotations

from kv_relay_audit.analysis.collisions import gold_collisions
from kv_relay_audit.contracts.donors import DONOR_POLICIES
from kv_relay_audit.tasks.natural import NaturalItem, NoMetadata


def _items(golds: str) -> list[NaturalItem]:
    return [
        NaturalItem(example_id=f"x-{index}", question="", gold=gold, metadata=NoMetadata())
        for index, gold in enumerate(golds)
    ]


def test_a_collision_is_an_example_whose_cyclic_donor_shares_its_gold() -> None:
    batches = [_items("AABA"), _items("CDCD")]

    collisions = gold_collisions("experiment", batches, DONOR_POLICIES["cyclic"])

    assert (collisions.examples, collisions.collisions) == (8, 2)
