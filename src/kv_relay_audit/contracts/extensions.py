"""Third-party systems the extensions run without vendoring them (README, "Extensions").

Every checkout and checkpoint an experiment names is a directory of one baseline root,
the directory a run is pointed at; the pinned revision is the one the paper's runs
used and is recorded with the experiment, not checked.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import model_validator

from kv_relay_audit.contracts.arms import Arm, ExtensionTransform, SenderSource
from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.contracts.design import ExperimentDesign
from kv_relay_audit.contracts.experiment import ParserContract, PerInstanceDecoding


class Checkout(ContractModel):
    directory: str
    """Relative to the baseline root."""
    repo: str
    revision: str

    def path(self, baseline_root: Path) -> Path:
        return baseline_root / self.directory


class Relay(ContractModel):
    source: SenderSource
    """The text the sender reads, whose cache is relayed."""
    transform: ExtensionTransform
    """``true``, ``deranged`` or ``zero``: the third-party systems run no random cache."""


def extension_relay(arm: Arm) -> Relay:
    """What a third-party system relays under ``arm``: one sender cache, whole."""
    transform = arm.transform
    if arm.sender_source is None or transform is None or transform == "random":
        raise ValueError(f"arm {arm.name} relays no sender cache a third-party system transforms")
    return Relay(source=arm.sender_source, transform=transform)


class ExtensionExperimentSpec(ExperimentDesign):
    """A third-party experiment: every arm relays one sender cache, so the experiment is
    a calibrated one."""

    parser_contract: ParserContract
    decoding: PerInstanceDecoding

    @model_validator(mode="after")
    def _arms_relay_one_sender_cache(self) -> ExtensionExperimentSpec:
        for name in self.arms:
            extension_relay(self.arm(name))
        return self

    def relay(self, arm: str) -> Relay:
        return extension_relay(self.arm(arm))
