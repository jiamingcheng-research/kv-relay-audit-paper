"""The C2C experiments and the per-batch documents a run writes.

A Qwen2.5-7B-Instruct sender and a Qwen3-8B receiver each prefill a carrier turn.
The receiver's carrier always holds the no-private text; the sender's holds the
text its arm names. For every receiver layer, the published C2C projector fuses the
mapped sender layer's cache into the receiver's, over the prefix both carriers
cover; the receiver then prefills its terminal turn on the fused cache and answers.

The arms map onto that pipeline as data: the sender source picks the sender's
carrier, the ``true`` transform fuses as is, ``deranged`` hands each example its
donor's sender cache before fusing, ``zero`` leaves the receiver cache without any
fused contribution, and receiver access to the true text adds it to the terminal
turn. The registry and the prose surface share all of it; each writes the document
layout its reader takes.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from kv_relay_audit.contracts.base import ContractModel, read_toml
from kv_relay_audit.contracts.experiment import Checkpoint
from kv_relay_audit.contracts.extensions import Checkout, ExtensionExperimentSpec
from kv_relay_audit.contracts.runtime import LedgerConfig, RuntimeEnvironment


class Fuser(Checkout):
    """The published projector checkpoint, one directory of a checkout of its repository."""

    projectors: str
    """The pair's directory in the checkout: ``config.json`` and ``final/``."""


class C2CExperimentSpec(ExtensionExperimentSpec):
    receiver: Checkpoint
    sender: Checkpoint
    system_message: str
    """Both carriers and the terminal turn open with it."""
    c2c: Checkout
    """The C2C code, whose projector class loads the fuser."""
    fuser: Fuser
    arm_order: Mapping[int, tuple[str, ...]]
    """The order a receiver seed runs the arms of each batch in."""

    @model_validator(mode="after")
    def _runs_every_arm_once_per_seed(self) -> C2CExperimentSpec:
        if set(self.arm_order) != set(self.seeds):
            raise ValueError(f"arm_order names seeds {sorted(self.arm_order)}, not {self.seeds}")
        for seed, order in self.arm_order.items():
            if sorted(order) != sorted(self.arms):
                raise ValueError(
                    f"arm_order for seed {seed} is not an order of the experiment's arms"
                )
        return self


def load_c2c_experiment(path: Path) -> C2CExperimentSpec:
    return read_toml(path, C2CExperimentSpec)


class C2CExample(ContractModel):
    example_id: str
    batch_index: int
    gold: str
    output_text: str
    generated_token_ids: tuple[int, ...]
    """Up to and including EOS."""
    ended_with_eos: bool
    cap_hit: bool
    parsed_label: str | None
    parse_passed: bool
    parse_reason: str | None
    correct: bool
    sampling_seed: int
    donor_example_id: str | None
    """The example whose sender cache was fused; None unless the arm is deranged."""
    sender_tokens: int | None
    """The sender carrier's length; None when nothing is fused."""
    receiver_carrier_tokens: int
    terminal_tokens: int
    fused_prefix_length: int
    """Receiver carrier rows the fuser rewrote at every layer: 0 when nothing is fused."""


class C2CArmRun(ContractModel):
    arm: str
    examples: tuple[C2CExample, ...]


class C2CRunConfig(LedgerConfig[C2CExperimentSpec]):
    runtime: RuntimeEnvironment


class C2CBatchIdentity(ContractModel):
    receiver_seed: int
    test_data_accessed: bool
    config: C2CRunConfig


class C2CRegistryBatch(ContractModel):
    """One registry batch under one receiver seed, every arm in the order it ran."""

    kind: Literal["c2c-registry-batch"] = "c2c-registry-batch"
    schema_version: Literal[1] = 1
    identity: C2CBatchIdentity
    batch_index: int
    arms: tuple[C2CArmRun, ...]


class C2CProseBatch(ContractModel):
    """One prose batch under one receiver seed, every arm in the order it ran."""

    kind: Literal["c2c-prose-batch"] = "c2c-prose-batch"
    schema_version: Literal[1] = 1
    receiver_seed: int
    test_data_accessed: bool
    batch_index: int
    config: C2CRunConfig
    arms: tuple[C2CArmRun, ...]
