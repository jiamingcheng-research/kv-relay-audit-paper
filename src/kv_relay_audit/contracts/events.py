"""Per-example evidence of the cache transform consumed by the receiver."""

from __future__ import annotations

from typing import Literal

from kv_relay_audit.contracts.arms import CacheTransform
from kv_relay_audit.contracts.base import ContractModel

CACHE_TRANSFORM_RULES: dict[CacheTransform, str] = {
    "true": "aligned relayed cache unchanged",
    "zero": "zeros_like K/V with original mask and positions",
    "deranged": "K/V and mask of each example taken from its donor example",
    "random": (
        "independent Gaussian K/V matched per example, layer, and tensor "
        "to true-cache mean and population standard deviation"
    ),
}


CACHE_ORIGINS: tuple[Literal["generated", "prompt"], ...] = ("generated", "prompt")
FIRST_CACHE_ROW = 0
CACHE_TRANSFORM_EVENT_SCHEMA = "cache-plan-event-v1"


class LayerKVShape(ContractModel):
    """One layer's key and value shape for a single example, ``[heads, rows, head_dim]``."""

    key: tuple[int, ...]
    value: tuple[int, ...]


class StepEvent(ContractModel):
    origins: tuple[Literal["generated", "prompt"], ...]
    rows: tuple[tuple[int, int], ...]
    transform: CacheTransform
    rule: str
    source_row_index: int
    source_example_id: str


class CacheTransformEvent(ContractModel):
    schema_version: Literal["cache-plan-event-v1"] = CACHE_TRANSFORM_EVENT_SCHEMA
    batch_index: int
    example_id: str
    steps: tuple[StepEvent, ...]
    pre_kv_shapes: tuple[LayerKVShape, ...]
    post_kv_shapes: tuple[LayerKVShape, ...]
    pre_mask_shape: tuple[int, ...]
    post_mask_shape: tuple[int, ...]
    pre_next_position_id: int
    position_source_row_index: int
    source_pre_next_position_id: int
    post_next_position_id: int
    post_kv_nonzero_count: int
