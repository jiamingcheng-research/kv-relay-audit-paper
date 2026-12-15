"""Cache transform arms.

An arm fixes what the sender reads, what happens to the relayed cache, and
what the receiver reads in its own prompt. Calibrated-regime arms choose the
private information the sender sees; natural-regime arms relay the task
input as it is, and ``no_relay`` runs the receiver alone, without a sender
pass or a cache. Each regime names its arms on its own: both have a ``zero``.
"""

from __future__ import annotations

from typing import Literal

from kv_relay_audit.contracts.base import ContractModel

ExtensionTransform = Literal["true", "zero", "deranged"]
CacheTransform = Literal[ExtensionTransform, "random"]

Regime = Literal["calibrated", "natural"]
SenderSource = Literal["true_private", "intact_no_private"]
ReceiverAccess = Literal["true_private"] | None


def requires_donors(transform: CacheTransform | None) -> bool:
    return transform == "deranged"


class Arm(ContractModel):
    name: str
    sender_source: SenderSource | None
    """The private information the planner reads; None in the natural regime."""
    transform: CacheTransform | None
    """None when no cache is relayed."""
    receiver_access: ReceiverAccess

    @property
    def needs_donors(self) -> bool:
        return requires_donors(self.transform)


def _calibrated(
    name: str,
    sender_source: SenderSource,
    transform: CacheTransform,
    receiver_access: ReceiverAccess,
) -> Arm:
    return Arm(
        name=name,
        sender_source=sender_source,
        transform=transform,
        receiver_access=receiver_access,
    )


def _natural(name: str, transform: CacheTransform | None) -> Arm:
    return Arm(
        name=name,
        sender_source=None,
        transform=transform,
        receiver_access=None,
    )


def _by_name(*arms: Arm) -> dict[str, Arm]:
    return {arm.name: arm for arm in arms}


PAPER_ARMS: dict[Regime, dict[str, Arm]] = {
    "calibrated": _by_name(
        _calibrated("true_private", "true_private", "true", None),
        _calibrated("constrained_deranged_private", "true_private", "deranged", None),
        _calibrated("intact_no_private", "intact_no_private", "true", None),
        _calibrated("zero", "true_private", "zero", None),
        _calibrated("direct_text_reference", "intact_no_private", "true", "true_private"),
        _calibrated("direct_text_true_private", "true_private", "true", "true_private"),
        _calibrated("direct_text_deranged", "true_private", "deranged", "true_private"),
    ),
    "natural": _by_name(
        _natural("true", "true"),
        _natural("deranged", "deranged"),
        _natural("zero", "zero"),
        _natural("random", "random"),
        _natural("no_relay", None),
    ),
}
