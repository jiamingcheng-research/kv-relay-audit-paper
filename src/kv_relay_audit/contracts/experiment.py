"""An experiment: the pre-registered design one production run executes.

An experiment fixes the backbone, task, batch geometry, donor policy and decoding;
a run picks one of its arms and one of its receiver seeds.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from kv_relay_audit.contracts.base import ContractModel, read_toml
from kv_relay_audit.contracts.design import BatchGeometry, ExperimentDesign

ParserContract = Literal["qwen-thinking", "final-line-last"]
BackboneFamily = Literal["qwen3", "mistral", "phi3"]
"""The Transformers architecture a checkpoint loads as (phi-4 is a Phi3 model)."""
CacheDType = Literal["bfloat16"]
Interface = Literal["full_cache", "latent_only"]
"""``latent_only`` keeps only each sender's newest ``latent_steps`` rows."""


class Checkpoint(ContractModel):
    """A Hugging Face model at a pinned revision, loaded in ``dtype``."""

    model: str
    revision: str
    dtype: CacheDType


class BackboneSpec(Checkpoint):
    family: BackboneFamily
    system_message: str
    parser_contract: ParserContract
    chat_template_kwargs: Mapping[str, str | bool] = Field(default_factory=dict)
    tokenizer_kwargs: Mapping[str, str | bool | int | float] = Field(default_factory=dict)


class RelayGeometry(BatchGeometry):
    """A LatentMAS relay's geometry: its batches and the latent rows each sender appends."""

    latent_steps: int = Field(gt=0)
    interface: Interface


class Sampling(ContractModel):
    temperature: float = Field(gt=0)
    top_p: float = Field(gt=0, le=1)
    per_instance: bool = False
    """Each example samples from its own generator, seeded from the receiver seed and its id."""


class Decoding(ContractModel):
    max_new_tokens: int = Field(gt=0)
    sampling: Sampling | None = None
    """None decodes greedily."""


class PerInstanceDecoding(Decoding):
    """Sampled decoding in which every example draws from its own seed."""

    sampling: Sampling

    @model_validator(mode="after")
    def _per_instance(self) -> PerInstanceDecoding:
        if not self.sampling.per_instance:
            raise ValueError(
                "this experiment samples each example from its own seed: set per_instance"
            )
        return self


class RelayExperimentSpec(ExperimentDesign):
    """A LatentMAS relay experiment."""

    backbone: BackboneSpec
    geometry: RelayGeometry
    decoding: Decoding
    intervention_seed: int = Field(ge=0)


def load_experiment(path: Path) -> RelayExperimentSpec:
    return read_toml(path, RelayExperimentSpec)
