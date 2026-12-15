"""The sender's and the receiver's user turns.

Both follow KVComm's QA templates: the sender's holds the private text as the
context; the receiver's holds the question, preceded by the true text as context
when the arm gives the receiver access to it, and is followed by the answer format.
"""

from __future__ import annotations

from kv_relay_audit.contracts.arms import Arm
from kv_relay_audit.tasks.answers import FINAL_SUFFIX
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem, receiver_visible_text
from pydantic import StrictInt, TypeAdapter
from transformers import PreTrainedTokenizerBase

from kv_relay_audit_kvcomm.upstream import QAPrompts

_TOKEN_IDS: TypeAdapter[list[StrictInt]] = TypeAdapter(list[StrictInt])
FINAL_INSTRUCTION = (
    "Output exactly one final field as the last non-empty line of the whole output:\n"
    f"{FINAL_SUFFIX}"
)


def sender_content(prompts: QAPrompts, text: str) -> str:
    return prompts.sender.format(instruction=prompts.instruction, context=text)


def receiver_content(prompts: QAPrompts, item: ReceiverItem, *, arm: Arm) -> str:
    visible_text = receiver_visible_text(item, arm)
    if visible_text is not None:
        query = prompts.context_and_question.format(
            instruction=prompts.instruction, context=visible_text, question=item.question
        )
    else:
        query = prompts.receiver.format(instruction=prompts.instruction, question=item.question)
    return f"{query}\n\n{FINAL_INSTRUCTION}"


def user_turn_ids(tokenizer: PreTrainedTokenizerBase, content: str) -> list[int]:
    """``content`` as the only user turn, with the generation prompt."""
    return _TOKEN_IDS.validate_python(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True
        )
    )
