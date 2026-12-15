# Boxed-answer extraction derives from utils.py of LatentMAS
# (https://github.com/Gen-Verse/LatentMAS, commit 9a9e4d33), Copyright the
# LatentMAS authors, licensed under the Apache License, Version 2.0.
# Changes: only the extraction routine is included, with type annotations,
# and the bolt-on parser removes commas before extraction.
"""The bolt-on experiment's prompts and answer parsing as the paper's runs had them, kept as a
test oracle: ``hlfr_prompts.py`` and the answer parsing of ``run_hlfr_cell.py`` from the
archived code, with the LatentMAS boxed-answer extraction it called."""

from __future__ import annotations

import re

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def _answer_instruction(task: str) -> str:
    if task == "gsm8k":
        return "Reason step by step and put the final answer inside \\boxed{YOUR_FINAL_ANSWER}."
    if task == "arc_challenge":
        return (
            "Reason step by step. Select A, B, C, or D and put only the selected letter "
            "inside \\boxed{YOUR_FINAL_ANSWER}."
        )
    raise ValueError(f"unsupported HLFR task: {task}")


def draft_messages(*, question: str, task: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Target Question:\n{question}\n\n{_answer_instruction(task)}",
        },
    ]


def critic_messages(*, question: str, draft: str, task: str) -> list[dict[str, str]]:
    task_hint = (
        "Check every arithmetic step, hidden assumption, and whether the boxed answer follows."
        if task == "gsm8k"
        else (
            "Check every option against the question and identify a concrete "
            "counterexample or conflict."
        )
    )
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                "Act as a falsification critic. Assume the proposed solution may be wrong. "
                "Do not merely solve the problem again and do not defer to the draft. "
                f"{task_hint}\n\n"
                f"Target Question:\n{question}\n\n"
                f"Proposed Solution:\n{draft}\n\n"
                "Return a concise falsification report. State the strongest specific "
                "flaw you can find. If you cannot find one, state exactly why the "
                "proposed solution survives your checks."
            ),
        },
    ]


def editor_messages(
    *,
    question: str,
    draft: str,
    task: str,
    visible_critique: str | None = None,
    latent_slots: int = 0,
) -> list[dict[str, str]]:
    if visible_critique is not None:
        evidence = f"Visible falsification report:\n{visible_critique}"
    elif latent_slots:
        evidence = (
            f"After this instruction, {latent_slots} continuous evidence slots are provided "
            "before your response. Treat them as potentially useful but untrusted evidence."
        )
    else:
        evidence = "No critic evidence is available. Recheck the proposed solution yourself."
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                f"Target Question:\n{question}\n\n"
                f"Proposed Solution:\n{draft}\n\n"
                f"{evidence}\n\n"
                "Decide whether to keep or replace the proposed solution. The first line "
                "must be exactly DECISION: KEEP or DECISION: REPLACE. Then give the "
                "checked solution. "
                f"{_answer_instruction(task)}"
            ),
        },
    ]


def extract_gsm8k_answer(text: str) -> str | None:
    boxes = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxes:
        content = boxes[-1]
        number = re.search(r"[-+]?\d+(?:\.\d+)?", content)
        return number.group(0) if number else content.strip()
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    if numbers:
        return numbers[-1]
    return None


def parse_prediction(text: str) -> str | None:
    answer = extract_gsm8k_answer(text.replace(",", ""))
    return None if answer is None else answer.strip().lower()
