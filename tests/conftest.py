from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, get_args

import pytest
from transformers import MistralConfig, Phi3Config, PretrainedConfig, Qwen3Config

from kv_relay_audit.backbone.loading import MODEL_CLASSES
from kv_relay_audit.contracts.experiment import BackboneFamily
from kv_relay_audit.testing import TINY_HEAD_DIM, save_tiny_checkpoint

if TYPE_CHECKING:
    from tests.support.commands import HLFRLedgers

_CONFIG_CLASSES: dict[BackboneFamily, type[PretrainedConfig]] = {
    "qwen3": Qwen3Config,
    "mistral": MistralConfig,
    "phi3": Phi3Config,
}


def _save_tiny_backbone(directory: Path, family: BackboneFamily, *, seed: int = 0) -> Path:
    # Phi3 infers its head dimension from the hidden size.
    head_dim = {} if family == "phi3" else {"head_dim": TINY_HEAD_DIM}
    return save_tiny_checkpoint(
        directory,
        _CONFIG_CLASSES[family],
        MODEL_CLASSES[family],
        layers=2,
        seed=seed,
        # Exercise the relay's resizing of a checkpoint with surplus embedding rows.
        surplus_embedding_rows=6,
        sliding_window=None,
        **head_dim,
    )


@pytest.fixture(scope="session")
def tiny_backbones(tmp_path_factory: pytest.TempPathFactory) -> dict[BackboneFamily, Path]:
    return {
        family: _save_tiny_backbone(tmp_path_factory.mktemp(f"tiny-{family}"), family)
        for family in get_args(BackboneFamily)
    }


@pytest.fixture(scope="session")
def tiny_qwen3(tiny_backbones: dict[BackboneFamily, Path]) -> Path:
    return tiny_backbones["qwen3"]


@pytest.fixture(scope="session")
def tiny_qwen3_critic(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Another random-weight Qwen3 with the same tokenizer."""
    return _save_tiny_backbone(tmp_path_factory.mktemp("tiny-qwen3-critic"), "qwen3", seed=1)


@pytest.fixture(scope="session")
def hlfr_spec(
    tmp_path_factory: pytest.TempPathFactory, tiny_qwen3: Path, tiny_qwen3_critic: Path
) -> Path:
    from tests.support.experiments import write_hlfr_experiment

    return write_hlfr_experiment(
        tmp_path_factory.mktemp("hlfr"), editor=tiny_qwen3, critic=tiny_qwen3_critic
    )


@pytest.fixture(scope="session")
def hlfr_run(hlfr_spec: Path) -> HLFRLedgers:
    from tests.support.commands import run_hlfr_commands

    return run_hlfr_commands(hlfr_spec)
