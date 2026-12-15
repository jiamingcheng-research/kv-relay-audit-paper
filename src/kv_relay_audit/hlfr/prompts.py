"""The draft, critic and editor prompts of the bolt-on experiment."""

from __future__ import annotations

from kv_relay_audit.chat import ChatMessage, system_user_chat
from kv_relay_audit.contracts.hlfr import HLFRTaskName
from kv_relay_audit.hlfr.task_rules import TASK_RULES


def draft_messages(*, system_message: str, task: HLFRTaskName, question: str) -> list[ChatMessage]:
    return system_user_chat(
        system_message, f"Target Question:\n{question}\n\n{TASK_RULES[task].answer_instruction}"
    )


def critic_messages(
    *, system_message: str, task: HLFRTaskName, question: str, draft: str
) -> list[ChatMessage]:
    return system_user_chat(
        system_message,
        "Act as a falsification critic. Assume the proposed solution may be wrong. "
        "Do not merely solve the problem again and do not defer to the draft. "
        f"{TASK_RULES[task].critic_hint}\n\n"
        f"Target Question:\n{question}\n\n"
        f"Proposed Solution:\n{draft}\n\n"
        "Return a concise falsification report. State the strongest specific "
        "flaw you can find. If you cannot find one, state exactly why the "
        "proposed solution survives your checks.",
    )


def editor_messages(
    *,
    system_message: str,
    task: HLFRTaskName,
    question: str,
    draft: str,
    visible_critique: str | None,
    latent_slots: int,
) -> list[ChatMessage]:
    """The editor reads the critique as text, or is told ``latent_slots`` slots follow
    its prompt, or, with neither, is told no critic evidence is available."""
    if visible_critique is not None and latent_slots:
        raise ValueError("the editor reads the critique as text or as slots, not both")
    if visible_critique is not None:
        evidence = f"Visible falsification report:\n{visible_critique}"
    elif latent_slots:
        evidence = (
            f"After this instruction, {latent_slots} continuous evidence slots are provided "
            "before your response. Treat them as potentially useful but untrusted evidence."
        )
    else:
        evidence = "No critic evidence is available. Recheck the proposed solution yourself."
    return system_user_chat(
        system_message,
        f"Target Question:\n{question}\n\n"
        f"Proposed Solution:\n{draft}\n\n"
        f"{evidence}\n\n"
        "Decide whether to keep or replace the proposed solution. The first line "
        "must be exactly DECISION: KEEP or DECISION: REPLACE. Then give the "
        f"checked solution. {TASK_RULES[task].answer_instruction}",
    )
