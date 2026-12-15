"""The KVComm experiment and its per-example ledger records.

Two copies of one checkpoint: the sender prefills a user turn holding its arm's
text, KVComm's communicator keeps the selected sender layers whole and every other
layer's first row, and the receiver generates from its own user turn on that cache,
one example at a time.

The arms map onto that pipeline as data: the sender source picks the sender's text,
``deranged`` prefills the donor's true text instead, ``zero`` zeroes the
communicated cache in place of its contents, and receiver access to the true text
adds it to the receiver's turn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from kv_relay_audit.contracts.arms import SenderSource
from kv_relay_audit.contracts.base import ContractModel, read_toml
from kv_relay_audit.contracts.design import TaskName
from kv_relay_audit.contracts.experiment import Checkpoint
from kv_relay_audit.contracts.extensions import Checkout, ExtensionExperimentSpec
from kv_relay_audit.contracts.runtime import LedgerConfig, RuntimeEnvironment


class Communicator(ContractModel):
    """KVComm's ``CVCommunicator`` arguments."""

    layer_from: int = Field(ge=0)
    layer_to: int = Field(ge=0)
    top_layers: float = Field(gt=0, le=1)
    layers: tuple[int, ...]
    """Sender layers passed whole; KVComm also always passes layer 0 whole."""
    attn_implementation: Literal["sdpa"]


class KVCommExperimentSpec(ExtensionExperimentSpec):
    model: Checkpoint
    """Both the sender and the receiver load it."""
    kvcomm: Checkout
    communicator: Communicator


def load_kvcomm_experiment(path: Path) -> KVCommExperimentSpec:
    return read_toml(path, KVCommExperimentSpec)


class KVCommRunConfig(LedgerConfig[KVCommExperimentSpec]):
    arm: str
    runtime: RuntimeEnvironment


class KVCommIdentity(ContractModel):
    benchmark: TaskName
    method: Literal["kvcomm"] = "kvcomm"
    model: str
    split: str
    seed: int
    example_id: str
    config: KVCommRunConfig


class KVCommReceiver(ContractModel):
    arm: str
    cache_source: SenderSource
    source_example_id: str
    """The example whose text the sender prefilled."""
    sampling_seed: int
    batch_index: int
    sender_prompt_tokens: int
    receiver_prompt_tokens: int
    communicated_lengths: tuple[int, ...]
    """Rows per layer of the cache the receiver starts from."""


class KVCommOutcome(ContractModel):
    raw_output: str
    generated_token_ids: tuple[int, ...]
    """Up to and including EOS."""
    parsed_label: str | None
    parse_passed: bool
    parse_reason: str | None
    correct: bool
    generation_cap_hit: bool
    eos_reached: bool


class KVCommRecord(ContractModel):
    kind: Literal["kvcomm"] = "kvcomm"
    schema_version: Literal[1] = 1
    identity: KVCommIdentity
    receiver: KVCommReceiver
    outcome: KVCommOutcome
    test_data_accessed: bool
