"""Per-example ledger records, schema version 1.

One JSONL line per (run, example). The relayed payload is priced with the KV
formula

    KV_bytes = 2 * L * H_kv * T * d_head * bytes_per_element

with ``H_kv`` the number of KV heads and ``T`` split into prompt rows (tokens
prefilled from rendered text, padding excluded) and latent rows (rows the
latent steps append).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from pydantic import JsonValue

from kv_relay_audit.contracts.arms import SenderSource
from kv_relay_audit.contracts.base import ContractModel
from kv_relay_audit.contracts.events import CacheTransformEvent
from kv_relay_audit.contracts.experiment import RelayExperimentSpec
from kv_relay_audit.contracts.runtime import LedgerConfig, RuntimeEnvironment

LEDGER_SCHEMA_VERSION = 1


class KVShape(ContractModel):
    """Cache geometry of one model; enough to price a KV row in bytes."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: str
    bytes_per_element: int

    @property
    def bytes_per_row(self) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.bytes_per_element


class RelayEvent(ContractModel):
    """One sender role's contribution to one example's relayed cache."""

    producer_role: str
    total_rows: int
    prompt_rows: int
    latent_rows: int
    kv_bytes_total: int
    prompt_kv_bytes: int
    latent_kv_bytes: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: str
    bytes_per_element: int
    padded_rows_added: int
    """Physical cache growth, padding included."""
    cache_rows_after: int


def relay_event(
    *,
    producer_role: str,
    shape: KVShape,
    prompt_rows: int,
    latent_rows: int,
    padded_rows_added: int,
    cache_rows_after: int,
) -> RelayEvent:
    total_rows = prompt_rows + latent_rows
    return RelayEvent(
        producer_role=producer_role,
        total_rows=total_rows,
        prompt_rows=prompt_rows,
        latent_rows=latent_rows,
        kv_bytes_total=shape.bytes_per_row * total_rows,
        prompt_kv_bytes=shape.bytes_per_row * prompt_rows,
        latent_kv_bytes=shape.bytes_per_row * latent_rows,
        num_layers=shape.num_layers,
        num_kv_heads=shape.num_kv_heads,
        head_dim=shape.head_dim,
        dtype=shape.dtype,
        bytes_per_element=shape.bytes_per_element,
        padded_rows_added=padded_rows_added,
        cache_rows_after=cache_rows_after,
    )


class RunConfig(LedgerConfig[RelayExperimentSpec]):
    arm: str
    runtime: RuntimeEnvironment


class Identity(ContractModel):
    benchmark: str
    method: Literal["latent_mas"]
    model: str
    split: str
    seed: int
    config: RunConfig
    example_id: str


class Visible(ContractModel):
    generated_tokens_per_role: Mapping[str, int]
    text_bytes_relayed: int


class Hidden(ContractModel):
    relay_events: tuple[RelayEvent, ...]
    kv_bytes_total: int
    prompt_kv_bytes: int
    latent_kv_bytes: int
    latent_vector_bytes: int

    @classmethod
    def of_relay_events(cls, relay_events: tuple[RelayEvent, ...]) -> Hidden:
        return cls(
            relay_events=relay_events,
            kv_bytes_total=sum(event.kv_bytes_total for event in relay_events),
            prompt_kv_bytes=sum(event.prompt_kv_bytes for event in relay_events),
            latent_kv_bytes=sum(event.latent_kv_bytes for event in relay_events),
            latent_vector_bytes=0,
        )


class Timing(ContractModel):
    ttft_per_role_sec: Mapping[str, float]
    e2e_sec: float
    """The batch wall clock divided by the batch size."""


class Outcome(ContractModel):
    prediction: str | None
    correct: bool
    raw_prediction: str
    generated_token_ids: tuple[int, ...]
    """The judger's tokens up to and including EOS, without padding."""


class BatchTiming(ContractModel):
    size: int
    wall_sec: float


class Receiver(ContractModel):
    arm: str
    cache_source: SenderSource | None
    """None in the natural regime."""
    relay_has_true_private: bool
    parse_passed: bool
    parse_reason: str | None
    generation_cap_hit: bool
    judger_generated_tokens: int
    example_id: str
    example_metadata: Mapping[str, JsonValue]
    cache_intervention_event: CacheTransformEvent | None
    """None when no cache was relayed."""
    task_telemetry: Mapping[str, JsonValue]


class LedgerRecord(ContractModel):
    schema_version: Literal[1] = LEDGER_SCHEMA_VERSION
    identity: Identity
    visible: Visible
    hidden: Hidden
    timing: Timing
    outcome: Outcome
    batch: BatchTiming
    receiver: Receiver
