from __future__ import annotations

from kv_relay_audit_c2c.prompts import carrier_chat, terminal_turn
from tests.stand_ins import PROSE_DATASET, REGISTRY_DATASET, SYSTEM, first_item

REGISTRY = first_item(REGISTRY_DATASET)
PROSE = first_item(PROSE_DATASET)

TRUE_REGISTRY = REGISTRY.private_text("true_private")
TRUE_DOCUMENT = PROSE.private_text("true_private")


def test_the_registry_carrier_is_the_archived_wording() -> None:
    chat = carrier_chat(REGISTRY, text=TRUE_REGISTRY, system_message=SYSTEM)

    assert chat == [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": "You are the carrier stage in a C2C relay system.\n\n"
            f"Registry at the cache-fusion boundary:\n{TRUE_REGISTRY}\n\n"
            f"Public query:\n{REGISTRY.question}\n\n"
            "Encode the registry and query for a later receiver-only final-solver section. "
            "Do not answer and\ndo not emit a FINAL field.",
        },
    ]


def test_the_prose_terminal_turn_shows_the_true_document_only_when_asked() -> None:
    shown = terminal_turn(PROSE, visible_text=TRUE_DOCUMENT)
    hidden = terminal_turn(PROSE, visible_text=None)

    assert shown["role"] == hidden["role"] == "user"
    assert shown["content"] == (
        "You are the final solver in a C2C relay system.\n\n"
        f"Document visible directly to the final solver:\n{TRUE_DOCUMENT}\n\n"
        f"Public query:\n{PROSE.question}\n\n"
        "Use the already-prefilled carrier state and any document visible in this terminal "
        "section. Reason\nas needed. After any thinking, output exactly one final field as the "
        "last non-empty line:\nFINAL: X\nwhere X is exactly one of A, B, C, or D. Do not output "
        "any other FINAL field."
    )
    assert hidden["content"] == shown["content"].replace(
        f"\nDocument visible directly to the final solver:\n{TRUE_DOCUMENT}\n", ""
    )
