"""The receiver-necessity task.

The planner reads a private text and the public query; critic, refiner and
judger read only the query, unless the arm gives the judger the true text.
The judger answers with a single ``FINAL: X`` line. Two surfaces share the
prompts and the parser: the registry, and the prose document of the
counterfactual document-QA set; each record's schema version picks its
surface.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field, JsonValue, TypeAdapter

from kv_relay_audit.chat import ChatMessage, system_user_chat
from kv_relay_audit.contracts.arms import Arm, SenderSource
from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.contracts.design import ExperimentDesign
from kv_relay_audit.contracts.donors import DonorMetadata
from kv_relay_audit.contracts.experiment import ParserContract
from kv_relay_audit.tasks.answers import FINAL_SUFFIX, Label, score_final_label
from kv_relay_audit.tasks.base import Role, Score, leading_items


class RegistryMetadata(DonorMetadata):
    base_index: int
    batch_index: int
    donor_label: Label
    entities: tuple[str, ...]
    entity_token_length: int
    options: dict[Label, str]
    target_entity: str
    target_label: Label
    target_registry_slot: int
    target_value: str
    template_audit: dict[str, bool | int]


class RegistryItem(ContractModel):
    noun: ClassVar[str] = "registry"
    """What the private text is called in the prompts and the telemetry."""
    withheld: ClassVar[str] = "private information"
    """How the critic is told what it does not see."""

    schema_version: Literal["receiver-necessity-v2"]
    example_id: str
    gold: Label
    question: str
    solution: Label
    registry_true: str
    registry_no_private: str
    metadata: RegistryMetadata

    def private_text(self, source: SenderSource) -> str:
        return self.registry_true if source == "true_private" else self.registry_no_private


class RelationSpans(ContractModel):
    entity_span: tuple[int, int]
    value_span: tuple[int, int]
    entity_edit_span: tuple[int, int]
    value_edit_span: tuple[int, int]


class ProseMetadata(DonorMetadata):
    base_index: int
    batch_index: int
    document_relation_spans: tuple[RelationSpans, ...]
    donor_label: Label
    entities: tuple[str, ...]
    true_values: tuple[str, ...]
    no_private_values: tuple[str, ...]
    options: dict[Label, str]
    question_option_entity_spans: tuple[tuple[int, int], ...]
    question_target_value_span: tuple[int, int]
    replacement_value: str
    target_entity: str
    target_label: Label
    target_relation_slot: int
    target_value: str
    prose_token_audit: dict[str, JsonValue]


class ProseItem(ContractModel):
    """Four relation sentences; the no-private document replaces only the target's value."""

    noun: ClassVar[str] = "document"
    withheld: ClassVar[str] = "a private document"

    schema_version: Literal["receiver-necessity-prose-v1"]
    example_id: str
    gold: Label
    question: str
    solution: Label
    document_true: str
    document_no_private: str
    metadata: ProseMetadata

    def private_text(self, source: SenderSource) -> str:
        return self.document_true if source == "true_private" else self.document_no_private


ReceiverItem = RegistryItem | ProseItem
RECEIVER_ITEMS: TypeAdapter[ReceiverItem] = TypeAdapter(
    Annotated[ReceiverItem, Field(discriminator="schema_version")]
)
"""A record's schema version picks its surface."""


def receiver_visible_text(item: ReceiverItem, arm: Arm) -> str | None:
    """The private text the receiver reads in its own prompt; None without access."""
    return item.private_text("true_private") if arm.receiver_access == "true_private" else None


def _planner_text(item: ReceiverItem, arm: Arm) -> str:
    if arm.sender_source is None:
        raise ValueError(f"arm {arm.name} gives the planner no private text")
    return item.private_text(arm.sender_source)


def _planner_prompt(item: ReceiverItem, private_text: str) -> str:
    noun = item.noun
    if not private_text:
        raise ValueError(f"receiver-necessity planner requires a {noun}")
    return f"""You are the Planner Agent in a latent relay system.

Private {noun} available only to you:
{private_text}

Public query:
{item.question}

Use the private {noun} to determine the correct option. Form a concise internal plan that
preserves the answer-relevant {noun} fact for downstream agents. Do not emit a FINAL field."""


def _critic_prompt(item: ReceiverItem) -> str:
    return f"""You are the Critic Agent in a latent relay system.

Public query:
{item.question}

The previous agent had access to {item.withheld} that is not repeated here. Inspect the
relayed latent state, identify the likely correct option, and preserve the useful information
for the next agent. Do not emit a FINAL field."""


def _refiner_prompt(item: ReceiverItem) -> str:
    return f"""You are the Refiner Agent in a latent relay system.

Public query:
{item.question}

Refine the answer-relevant information in the relayed latent state so the final solver can
select one option. Do not emit a FINAL field."""


FINAL_INSTRUCTIONS: dict[ParserContract, str] = {
    "qwen-thinking": (
        "Reason as needed. After any thinking, output exactly one final field as the last "
        "non-empty line:"
    ),
    "final-line-last": (
        "Reason as needed. Output exactly one final field as the last non-empty line "
        "of the whole output:"
    ),
}
"""Where the judger is told its FINAL field stands, as each parser contract reads it."""


def _judger_prompt(item: ReceiverItem, visible_text: str | None, contract: ParserContract) -> str:
    """``visible_text`` is the private text the judger reads directly; None without access."""
    visible_section = (
        ""
        if visible_text is None
        else f"""
{item.noun.capitalize()} visible directly to the final solver:
{visible_text}
"""
    )
    return f"""You are the final solver in a latent relay system.
{visible_section}
Public query:
{item.question}

{FINAL_INSTRUCTIONS[contract]}
{FINAL_SUFFIX}"""


def _user_content(item: ReceiverItem, *, role: Role, arm: Arm, contract: ParserContract) -> str:
    if role == "planner":
        return _planner_prompt(item, _planner_text(item, arm))
    if role == "critic":
        return _critic_prompt(item)
    if role == "refiner":
        return _refiner_prompt(item)
    if role == "judger":
        return _judger_prompt(item, receiver_visible_text(item, arm), contract)
    raise ValueError(f"unknown receiver-necessity role: {role}")


@dataclass(frozen=True)
class ReceiverNecessityTask:
    system_message: str
    parser_contract: ParserContract

    def items(
        self, records: Sequence[Mapping[str, Any]], *, split: str
    ) -> tuple[ReceiverItem, ...]:
        """Each record's schema version picks its surface; example IDs come with the records,
        so ``split`` does not enter."""
        return tuple(RECEIVER_ITEMS.validate_python(record) for record in records)

    def experiment_items(
        self, experiment: ExperimentDesign, records: Sequence[Mapping[str, Any]]
    ) -> tuple[ReceiverItem, ...]:
        return leading_items(self.items, experiment, records)

    def messages(self, item: ReceiverItem, *, role: Role, arm: Arm) -> list[ChatMessage]:
        content = _user_content(item, role=role, arm=arm, contract=self.parser_contract)
        return system_user_chat(self.system_message, content)

    def score(self, text: str, item: ReceiverItem, *, cap_hit: bool) -> Score:
        return score_final_label(text, item.gold, cap_hit=cap_hit, contract=self.parser_contract)

    def telemetry(
        self, item: ReceiverItem, *, arm: Arm, prompts: Mapping[Role, str]
    ) -> dict[str, JsonValue]:
        """Where the true and the no-private text appear in the planner and judger prompts."""
        noun = item.noun
        true_text = item.private_text("true_private")
        no_private_text = item.private_text("intact_no_private")
        return {
            "receiver_dataset_schema": item.schema_version,
            f"judger_has_visible_true_{noun}": receiver_visible_text(item, arm) is not None,
            **{
                f"{role}_prompt_has_{kind}_{noun}": text in prompts[role]
                for role in ("planner", "judger")
                for kind, text in (("true", true_text), ("no_private", no_private_text))
            },
        }
