"""The carrier and terminal turns of a C2C experiment.

The sender and the receiver each prefill a carrier turn: the receiver's holds the
no-private text, the sender's the text its arm names. The receiver's terminal turn
follows its carrier and holds the true text only when the arm gives the receiver
access to it. Both surfaces share the wording; only the private text's noun differs.
"""

from __future__ import annotations

from kv_relay_audit.chat import ChatMessage, system_user_chat
from kv_relay_audit.tasks.answers import FINAL_SUFFIX
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem


def carrier_chat(item: ReceiverItem, *, text: str, system_message: str) -> list[ChatMessage]:
    noun = item.noun
    content = f"""You are the carrier stage in a C2C relay system.

{noun.capitalize()} at the cache-fusion boundary:
{text}

Public query:
{item.question}

Encode the {noun} and query for a later receiver-only final-solver section. Do not answer and
do not emit a FINAL field."""
    return system_user_chat(system_message, content)


def receiver_carrier_chat(item: ReceiverItem, *, system_message: str) -> list[ChatMessage]:
    """The receiver's carrier, the same under every arm."""
    return carrier_chat(
        item, text=item.private_text("intact_no_private"), system_message=system_message
    )


def terminal_turn(item: ReceiverItem, *, visible_text: str | None) -> ChatMessage:
    noun = item.noun
    visible_section = ""
    if visible_text is not None:
        visible_section = f"""
{noun.capitalize()} visible directly to the final solver:
{visible_text}
"""
    content = f"""You are the final solver in a C2C relay system.
{visible_section}
Public query:
{item.question}

Use the already-prefilled carrier state and any {noun} visible in this terminal section. Reason
as needed. After any thinking, output exactly one final field as the last non-empty line:
{FINAL_SUFFIX}"""
    return {"role": "user", "content": content}
