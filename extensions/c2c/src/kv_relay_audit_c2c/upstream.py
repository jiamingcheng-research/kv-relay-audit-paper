"""C2C's projector class, imported from its checkout, and the published projectors.

A projector directory holds ``config.json`` (how the pair was trained) and
``final/``: ``projector_config.json`` maps each receiver layer to the sender layer
and projector that fuse into it, and ``projector_<i>.json`` / ``projector_<i>.pt``
hold projector ``i``'s constructor arguments and weights.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from kv_relay_audit.contracts.c2c import C2CExperimentSpec
from kv_relay_audit.upstream import import_from_checkout
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, TypeAdapter


def projector_class(checkout: Path) -> Callable[..., torch.nn.Module]:
    """``rosetta.model.projector.C2CProjector`` from the C2C checkout at ``checkout``."""
    return import_from_checkout(checkout, "rosetta.model.projector").C2CProjector


class _UpstreamFile(BaseModel):
    """The keys read from one of C2C's files; the others are C2C's own."""

    model_config = ConfigDict(frozen=True)


class _Training(_UpstreamFile):
    include_response: StrictBool
    is_do_alignment: StrictBool


class _TrainingConfig(_UpstreamFile):
    model: _Training


class _SerializedDtype(_UpstreamFile):
    type: Literal["torch.dtype"] = Field(alias="__type__")
    value: str


class _ConstructorArguments(_UpstreamFile):
    model_config = ConfigDict(frozen=True, extra="allow")

    dtype: _SerializedDtype


class _ProjectorFile(_UpstreamFile):
    init_args: _ConstructorArguments


_LayerMapping = dict[str, dict[str, dict[str, list[tuple[StrictInt, StrictInt]]]]]
_LAYER_MAPPING: TypeAdapter[_LayerMapping] = TypeAdapter(_LayerMapping)
"""``{"0": {"1": {receiver_layer: [[sender_layer, projector]]}}}``: model 1 into model 0."""


@dataclass(frozen=True)
class LayerPair:
    receiver_layer: int
    sender_layer: int
    projector: int


@dataclass(frozen=True)
class Fuser:
    projectors: tuple[torch.nn.Module, ...]
    pairs: tuple[LayerPair, ...]
    """One per receiver layer, in layer order."""

    @property
    def dtype(self) -> torch.dtype:
        return next(self.projectors[0].parameters()).dtype


def _layer_pairs(path: Path) -> tuple[LayerPair, ...]:
    mapping = _LAYER_MAPPING.validate_json(path.read_bytes())["0"]["1"]
    pairs = []
    for receiver_layer, sources in mapping.items():
        if len(sources) != 1:
            raise ValueError(f"receiver layer {receiver_layer} has {len(sources)} sender layers")
        ((sender_layer, projector),) = sources
        pairs.append(LayerPair(int(receiver_layer), sender_layer, projector))
    pairs.sort(key=lambda pair: pair.receiver_layer)
    if [pair.receiver_layer for pair in pairs] != list(range(len(pairs))):
        raise ValueError("the projector mapping does not cover the receiver layers in order")
    return tuple(pairs)


def _constructor_arguments(path: Path) -> dict[str, Any]:
    arguments = _ProjectorFile.model_validate_json(path.read_bytes()).init_args
    return {**(arguments.model_extra or {}), "dtype": getattr(torch, arguments.dtype.value)}


def load_fuser(
    directory: Path, *, projector: Callable[..., torch.nn.Module], device: torch.device
) -> Fuser:
    """The projectors in ``directory``, in evaluation mode on ``device``."""
    training = _TrainingConfig.model_validate_json((directory / "config.json").read_bytes()).model
    if training.include_response or training.is_do_alignment:
        raise ValueError(f"{directory}: the fusion runs only projectors trained without alignment")
    final = directory / "final"
    pairs = _layer_pairs(final / "projector_config.json")
    projectors = []
    for index in range(1 + max(pair.projector for pair in pairs)):
        module = projector(**_constructor_arguments(final / f"projector_{index}.json"))
        state = torch.load(final / f"projector_{index}.pt", map_location="cpu", weights_only=True)
        module.load_state_dict(state, strict=True)
        projectors.append(module.to(device).eval().requires_grad_(False))
    return Fuser(projectors=tuple(projectors), pairs=pairs)


def experiment_fuser(
    experiment: C2CExperimentSpec, baseline_root: Path, device: torch.device
) -> Fuser:
    return load_fuser(
        experiment.fuser.path(baseline_root) / experiment.fuser.projectors,
        projector=projector_class(experiment.c2c.path(baseline_root)),
        device=device,
    )
