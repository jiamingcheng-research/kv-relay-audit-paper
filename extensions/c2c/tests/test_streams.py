from __future__ import annotations

import pytest
from kv_relay_audit.contracts.arms import PAPER_ARMS
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem
from kv_relay_audit.testing import byte_tokenizer

from kv_relay_audit_c2c.streams import receiver_carrier, receiver_streams, sender_stream
from tests.stand_ins import PROSE_DATASET, REGISTRY_DATASET, SYSTEM, first_item

REGISTRY = first_item(REGISTRY_DATASET)
PROSE = first_item(PROSE_DATASET)

ARMS = PAPER_ARMS["calibrated"]


@pytest.mark.parametrize("item", [REGISTRY, PROSE], ids=["registry", "prose"])
def test_the_receiver_carrier_holds_the_no_private_text_under_every_arm(
    item: ReceiverItem,
) -> None:
    tokenizer = byte_tokenizer()
    streams = {
        name: receiver_streams(tokenizer, item, arm=arm, system_message=SYSTEM)
        for name, arm in ARMS.items()
    }

    assert {row.carrier for row in streams.values()} == {
        receiver_carrier(tokenizer, item, system_message=SYSTEM)
    }
    no_private = tokenizer.decode(list(streams["zero"].carrier))
    assert item.private_text("intact_no_private") in no_private
    assert item.private_text("true_private") not in no_private
    true_text = item.private_text("true_private")
    assert true_text in tokenizer.decode(list(streams["direct_text_reference"].terminal))
    assert true_text not in tokenizer.decode(list(streams["intact_no_private"].terminal))
    assert tokenizer.decode(list(streams["zero"].terminal)).endswith("<|im_start|>assistant\n")


def test_the_sender_reads_its_source_and_the_no_private_sender_matches_the_receiver() -> None:
    tokenizer = byte_tokenizer()
    receiver = receiver_streams(
        tokenizer, REGISTRY, arm=ARMS["intact_no_private"], system_message=SYSTEM
    )

    true_sender = sender_stream(tokenizer, REGISTRY, source="true_private", system_message=SYSTEM)

    assert REGISTRY.private_text("true_private") in tokenizer.decode(list(true_sender))
    assert (
        sender_stream(tokenizer, REGISTRY, source="intact_no_private", system_message=SYSTEM)
        == receiver.carrier
    )
