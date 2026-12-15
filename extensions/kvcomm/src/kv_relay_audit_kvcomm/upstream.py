"""KVComm's communicator and its QA prompt templates, both read from its checkout.

The templates are the constants of the checkout's ``eval.py``, read as literals
without running the module, so the experiment's prompts are KVComm's own.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

import torch
from kv_relay_audit.upstream import import_from_checkout
from transformers.cache_utils import DynamicCache


class SenderOutput(Protocol):
    @property
    def past_key_values(self) -> DynamicCache: ...


class Generated(Protocol):
    @property
    def sequences(self) -> torch.Tensor: ...


class CVCommunicator(Protocol):
    """What the run calls on KVComm's ``CVCommunicator``."""

    A: Callable[..., SenderOutput]
    """The sender model."""

    @property
    def device(self) -> torch.device: ...

    def to(self, device: torch.device) -> CVCommunicator: ...

    def prepare_key_cache(self, past_key_values: DynamicCache) -> DynamicCache: ...

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> Generated: ...


def communicator_module(checkout: Path) -> ModuleType:
    """KVComm's ``models``, which defines ``CVCommunicator``."""
    return import_from_checkout(checkout, "models")


def communicator_class(checkout: Path) -> Callable[..., CVCommunicator]:
    return communicator_module(checkout).CVCommunicator


@dataclass(frozen=True)
class QAPrompts:
    instruction: str
    """``QA_INSTRUCTION``."""
    sender: str
    """``COMMUNICATION_QA_MSG_TEMPLATE_A``: the instruction and the context."""
    receiver: str
    """``COMMUNICATION_QA_MSG_TEMPLATE_B``: the instruction and the question."""
    context_and_question: str
    """``SKTLINE_QA_MSG_TEMPLATE``: the instruction, the context and the question."""


QA_CONSTANTS = {
    "QA_INSTRUCTION": "instruction",
    "COMMUNICATION_QA_MSG_TEMPLATE_A": "sender",
    "COMMUNICATION_QA_MSG_TEMPLATE_B": "receiver",
    "SKTLINE_QA_MSG_TEMPLATE": "context_and_question",
}


def qa_prompts(checkout: Path) -> QAPrompts:
    tree = ast.parse((checkout / "eval.py").read_text(encoding="utf-8"))
    values = {
        QA_CONSTANTS[target.id]: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in QA_CONSTANTS
    }
    missing = sorted(set(QA_CONSTANTS.values()) - values.keys())
    if missing:
        raise ValueError(f"{checkout / 'eval.py'} defines no {missing}")
    return QAPrompts(**values)
