from __future__ import annotations

from pathlib import Path

import pytest
import torch
from kv_relay_audit.contracts.arms import PAPER_ARMS, SenderSource
from kv_relay_audit.contracts.donors import cyclic_donors
from kv_relay_audit.contracts.extensions import extension_relay

from kv_relay_audit_c2c.fusion import Carrier, fused_cache
from kv_relay_audit_c2c.upstream import Fuser, load_fuser, projector_class
from tests.stand_ins import HEAD_DIM, KV_HEADS, RECEIVER_LAYERS, SENDER_LAYERS, write_projectors

RELAYS = {name: extension_relay(arm) for name, arm in PAPER_ARMS["calibrated"].items()}
ROWS = 3


def _carrier(layers: int, lengths: tuple[int, ...], offset: float) -> Carrier:
    width = max(lengths)
    return Carrier(
        layers=tuple(
            (
                torch.full((ROWS, KV_HEADS, width, HEAD_DIM), offset + layer, dtype=torch.bfloat16)
                + torch.arange(ROWS, dtype=torch.bfloat16).view(ROWS, 1, 1, 1),
                torch.full(
                    (ROWS, KV_HEADS, width, HEAD_DIM), -offset - layer, dtype=torch.bfloat16
                ),
            )
            for layer in range(layers)
        ),
        lengths=lengths,
    )


RECEIVER = _carrier(RECEIVER_LAYERS, (4, 6, 5), 0.0)
SENDERS: dict[SenderSource, Carrier] = {
    "true_private": _carrier(SENDER_LAYERS, (5, 3, 7), 10.0),
    "intact_no_private": _carrier(SENDER_LAYERS, (4, 6, 5), 20.0),
}


@pytest.fixture(scope="module")
def fuser(baseline_root: Path) -> Fuser:
    directory = baseline_root / "C2C_Fuser" / "qwen3_8b+qwen2.5_7b_Fuser"
    return load_fuser(
        directory, projector=projector_class(baseline_root / "C2C"), device=torch.device("cpu")
    )


def test_the_projectors_load_in_their_published_layout(fuser: Fuser) -> None:
    assert [(pair.receiver_layer, pair.sender_layer) for pair in fuser.pairs] == [
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 2),
    ]
    assert fuser.dtype == torch.bfloat16
    assert not any(projector.training for projector in fuser.projectors)


def test_projectors_trained_with_alignment_are_rejected(
    tmp_path: Path, baseline_root: Path
) -> None:
    checkout = baseline_root / "C2C"
    directory = write_projectors(tmp_path / "aligned", checkout=checkout, alignment=True)

    with pytest.raises(ValueError, match="without alignment"):
        load_fuser(directory, projector=projector_class(checkout), device=torch.device("cpu"))


def test_the_zero_arm_leaves_the_receiver_cache_and_fuses_nothing(fuser: Fuser) -> None:
    fused = fused_cache(RELAYS["zero"], fuser=fuser, receiver=RECEIVER, senders={}, donors=None)

    assert fused.layers is RECEIVER.layers
    assert fused.prefix_lengths == (0, 0, 0)
    assert fused.sender_lengths is None


def test_fusion_rewrites_only_the_prefix_both_carriers_cover(fuser: Fuser) -> None:
    fused = fused_cache(
        RELAYS["true_private"], fuser=fuser, receiver=RECEIVER, senders=SENDERS, donors=None
    )

    assert fused.prefix_lengths == (4, 3, 5)
    for (key, value), (kept_key, kept_value) in zip(fused.layers, RECEIVER.layers, strict=True):
        for row, prefix in enumerate(fused.prefix_lengths):
            assert torch.equal(key[row, :, prefix:], kept_key[row, :, prefix:])
            assert torch.equal(value[row, :, prefix:], kept_value[row, :, prefix:])
            assert not torch.equal(key[row, :, :prefix], kept_key[row, :, :prefix])


def test_a_deranged_arm_fuses_each_example_with_its_donors_sender_rows(fuser: Fuser) -> None:
    donors = cyclic_donors(ROWS)
    deranged = fused_cache(
        RELAYS["constrained_deranged_private"],
        fuser=fuser,
        receiver=RECEIVER,
        senders=SENDERS,
        donors=donors,
    )
    by_hand = fused_cache(
        RELAYS["true_private"],
        fuser=fuser,
        receiver=RECEIVER,
        senders={"true_private": SENDERS["true_private"].rows(donors.sources)},
        donors=None,
    )

    assert deranged.sender_lengths == (3, 7, 5)
    assert deranged.prefix_lengths == by_hand.prefix_lengths == (3, 6, 5)
    for layer, expected in zip(deranged.layers, by_hand.layers, strict=True):
        assert all(torch.equal(*pair) for pair in zip(layer, expected, strict=True))
    with pytest.raises(ValueError, match="donor assignment"):
        fused_cache(
            RELAYS["constrained_deranged_private"],
            fuser=fuser,
            receiver=RECEIVER,
            senders=SENDERS,
            donors=None,
        )


def test_the_direct_text_reference_cache_is_the_intact_no_private_cache(fuser: Fuser) -> None:
    caches = [
        fused_cache(RELAYS[name], fuser=fuser, receiver=RECEIVER, senders=SENDERS, donors=None)
        for name in ("intact_no_private", "direct_text_reference")
    ]

    for first, second in zip(caches[0].layers, caches[1].layers, strict=True):
        assert all(torch.equal(*pair) for pair in zip(first, second, strict=True))
