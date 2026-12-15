from __future__ import annotations

from pathlib import Path

import pytest
from kv_relay_audit.contracts.arms import PAPER_ARMS, SenderSource
from kv_relay_audit.jsonl import read_json_lines
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem, ReceiverNecessityTask
from kv_relay_audit.testing import byte_tokenizer

from kv_relay_audit_kvcomm.prompts import (
    receiver_content,
    sender_content,
    user_turn_ids,
)
from kv_relay_audit_kvcomm.upstream import QAPrompts, qa_prompts
from tests.stand_ins import REPO

ARMS = PAPER_ARMS["calibrated"]


@pytest.fixture(scope="module")
def examples() -> dict[str, ReceiverItem]:
    path = REPO / "data" / "receiver-necessity-qwen3.jsonl"
    rows = read_json_lines(path, limit=2)
    task = ReceiverNecessityTask(system_message="", parser_contract="qwen-thinking")
    item, donor = task.items(rows, split="calibration")
    return {"item": item, "donor": donor}


@pytest.fixture(scope="module")
def prompts() -> QAPrompts:
    return QAPrompts(
        instruction="Answer from the context.",
        sender="I: {instruction} C: {context}",
        receiver="I: {instruction} Q: {question}",
        context_and_question="I: {instruction} C: {context} Q: {question}",
    )


def test_the_templates_are_read_from_the_checkouts_eval_module_without_running_it(
    baseline_root: Path,
    prompts: QAPrompts,
) -> None:
    assert qa_prompts(baseline_root / "KVComm-ICLR") == prompts


def test_a_checkout_without_the_templates_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "eval.py").write_text('QA_INSTRUCTION = "x"\n')

    with pytest.raises(ValueError, match="defines no"):
        qa_prompts(tmp_path)


TRUE_CONTEXT = """- epezfgy keeps signal word zgnfjve.
- uqnrrls keeps signal word ztweytp.
- nninmfw keeps signal word zegvxwg.
- mhsphjs keeps signal word zqhrugt."""
DONOR_CONTEXT = """- lwwelqw keeps signal word zmukuxw.
- ztnsqkt keeps signal word znwwhjm.
- vrfkkly keeps signal word znuegvx.
- kfmhxln keeps signal word ztvqtri."""
OTHER_CONTEXT = """- epezfgy wears fabric tone yxrmqkf.
- uqnrrls wears fabric tone ypwigwz.
- nninmfw wears fabric tone ypxuevs.
- mhsphjs wears fabric tone ywzlklg."""
QUESTION = """Which resident keeps signal word zgnfjve?
A. nninmfw
B. uqnrrls
C. mhsphjs
D. epezfgy

Output exactly one final field as the last non-empty line of the whole output:
FINAL: X
where X is exactly one of A, B, C, or D. Do not output any other FINAL field."""


@pytest.mark.parametrize(
    ("item", "source", "context"),
    [
        ("item", "true_private", TRUE_CONTEXT),
        ("donor", "true_private", DONOR_CONTEXT),
        ("item", "intact_no_private", OTHER_CONTEXT),
    ],
)
def test_sender_formats_the_supplied_context(
    prompts: QAPrompts,
    examples: dict[str, ReceiverItem],
    item: str,
    source: SenderSource,
    context: str,
) -> None:
    sender = sender_content(prompts, examples[item].private_text(source))
    assert sender == f"I: Answer from the context. C: {context}"


RELAYED = f"I: Answer from the context. Q: {QUESTION}"
DIRECT = f"I: Answer from the context. C: {TRUE_CONTEXT} Q: {QUESTION}"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("true_private", RELAYED),
        ("constrained_deranged_private", RELAYED),
        ("zero", RELAYED),
        ("intact_no_private", RELAYED),
        ("direct_text_reference", DIRECT),
    ],
)
def test_receiver_prompt_by_arm(
    prompts: QAPrompts, examples: dict[str, ReceiverItem], name: str, expected: str
) -> None:
    assert receiver_content(prompts, examples["item"], arm=ARMS[name]) == expected


def test_a_turn_is_the_only_user_message_with_the_generation_prompt() -> None:
    tokenizer = byte_tokenizer()

    ids = user_turn_ids(tokenizer, "hello")

    assert tokenizer.decode(ids) == "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
