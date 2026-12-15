"""The token streams the sender and the receiver prefill."""

from __future__ import annotations

from dataclasses import dataclass

from kv_relay_audit.chat import ChatMessage
from kv_relay_audit.contracts.arms import Arm, SenderSource
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem, receiver_visible_text
from transformers import PreTrainedTokenizerBase

from kv_relay_audit_c2c.prompts import carrier_chat, receiver_carrier_chat, terminal_turn


def _rendered(
    tokenizer: PreTrainedTokenizerBase, chat: list[ChatMessage], *, add_generation_prompt: bool
) -> str:
    text = tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    if not isinstance(text, str):
        raise TypeError("the chat template must render to a string")
    return text


def _token_ids(tokenizer: PreTrainedTokenizerBase, text: str) -> tuple[int, ...]:
    return tuple(int(token) for token in tokenizer(text, add_special_tokens=False)["input_ids"])


def sender_stream(
    tokenizer: PreTrainedTokenizerBase,
    item: ReceiverItem,
    *,
    source: SenderSource,
    system_message: str,
) -> tuple[int, ...]:
    chat = carrier_chat(item, text=item.private_text(source), system_message=system_message)
    return _token_ids(tokenizer, _rendered(tokenizer, chat, add_generation_prompt=False))


@dataclass(frozen=True)
class ReceiverStreams:
    carrier: tuple[int, ...]
    terminal: tuple[int, ...]
    """The rest of the full stream, generation prompt included."""


def receiver_carrier(
    tokenizer: PreTrainedTokenizerBase, item: ReceiverItem, *, system_message: str
) -> tuple[int, ...]:
    chat = receiver_carrier_chat(item, system_message=system_message)
    return _token_ids(tokenizer, _rendered(tokenizer, chat, add_generation_prompt=False))


def receiver_streams(
    tokenizer: PreTrainedTokenizerBase, item: ReceiverItem, *, arm: Arm, system_message: str
) -> ReceiverStreams:
    """The receiver's carrier, and its terminal turn as the tokens the full stream adds."""
    chat = receiver_carrier_chat(item, system_message=system_message)
    carrier_text = _rendered(tokenizer, chat, add_generation_prompt=False)
    full_text = _rendered(
        tokenizer,
        [*chat, terminal_turn(item, visible_text=receiver_visible_text(item, arm))],
        add_generation_prompt=True,
    )
    if not full_text.startswith(carrier_text):
        raise ValueError(f"{item.example_id}: the carrier does not render as the stream's prefix")
    carrier = _token_ids(tokenizer, carrier_text)
    full = _token_ids(tokenizer, full_text)
    if full[: len(carrier)] != carrier or len(full) == len(carrier):
        raise ValueError(f"{item.example_id}: the carrier tokens are not a proper stream prefix")
    return ReceiverStreams(carrier=carrier, terminal=full[len(carrier) :])
