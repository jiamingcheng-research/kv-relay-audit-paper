from __future__ import annotations

import json

import pytest

from kv_relay_audit.contracts.arms import PAPER_ARMS, Arm
from kv_relay_audit.contracts.hlfr import HLFRTaskName
from kv_relay_audit.hlfr.prompts import critic_messages, draft_messages, editor_messages
from kv_relay_audit.tasks.base import Role
from kv_relay_audit.tasks.benchmarks import BENCHMARKS
from kv_relay_audit.tasks.natural import Benchmark, NaturalItem, NaturalTask, NoMetadata
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem, ReceiverNecessityTask
from tests.support.experiments import dataset_items
from tests.support.paths import DATASET, FIXTURES, PROSE_DATASET

PROMPTS = json.loads((FIXTURES / "prompts.json").read_text())
ROLES = ("planner", "critic", "refiner", "judger")


def chat(content: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": "System."}, {"role": "user", "content": content}]


@pytest.mark.parametrize("benchmark", BENCHMARKS.values(), ids=lambda b: b.name)
@pytest.mark.parametrize("arm", PAPER_ARMS["natural"].values(), ids=lambda a: a.name)
@pytest.mark.parametrize("role", ROLES)
def test_natural_prompts(benchmark: Benchmark, arm: Arm, role: Role) -> None:
    task = NaturalTask(benchmark, system_message="System.", parser_contract="qwen-thinking")
    item = NaturalItem(example_id="example", question="Question?", gold="A", metadata=NoMetadata())
    assert task.messages(item, role=role, arm=arm) == chat(PROMPTS[benchmark.name][role])


PRIVATE_TASK = ReceiverNecessityTask(system_message="System.", parser_contract="qwen-thinking")


@pytest.fixture(
    scope="module",
    params=[("registry", DATASET), ("prose", PROSE_DATASET)],
    ids=lambda case: case[0],
)
def private_example(request: pytest.FixtureRequest) -> tuple[str, ReceiverItem]:
    name, dataset = request.param
    return name, dataset_items(PRIVATE_TASK, dataset)[0]


@pytest.mark.parametrize("arm", PAPER_ARMS["calibrated"].values(), ids=lambda a: a.name)
@pytest.mark.parametrize("role", ROLES)
def test_private_prompts(private_example: tuple[str, ReceiverItem], arm: Arm, role: Role) -> None:
    name, item = private_example
    variant = role if role in ("critic", "refiner") else PROMPTS["arms"][arm.name][role]
    assert PRIVATE_TASK.messages(item, role=role, arm=arm) == chat(PROMPTS[name][variant])


@pytest.fixture(params=["gsm8k", "arc_challenge"])
def hlfr_task(request: pytest.FixtureRequest) -> HLFRTaskName:
    return request.param


def test_hlfr_draft_prompt(hlfr_task: HLFRTaskName) -> None:
    messages = draft_messages(system_message="System.", task=hlfr_task, question="Question?")
    assert messages == chat(PROMPTS["hlfr"][hlfr_task]["draft"])


def test_hlfr_critic_prompt(hlfr_task: HLFRTaskName) -> None:
    messages = critic_messages(
        system_message="System.", task=hlfr_task, question="Question?", draft="Draft."
    )
    assert messages == chat(PROMPTS["hlfr"][hlfr_task]["critic"])


@pytest.mark.parametrize(
    ("mode", "critique", "slots"),
    [("text", "Critique.", 0), ("latent", None, 2), ("none", None, 0)],
)
def test_hlfr_editor_prompt(
    hlfr_task: HLFRTaskName, mode: str, critique: str | None, slots: int
) -> None:
    messages = editor_messages(
        system_message="System.",
        task=hlfr_task,
        question="Question?",
        draft="Draft.",
        visible_critique=critique,
        latent_slots=slots,
    )
    assert messages == chat(PROMPTS["hlfr"][hlfr_task][mode])
