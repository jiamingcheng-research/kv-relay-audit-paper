from __future__ import annotations

from pathlib import Path

import pytest
from kv_relay_audit.testing import TINY_HEAD_DIM, save_tiny_checkpoint
from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

from tests.stand_ins import LAYERS, write_baseline_root


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tiny_checkpoint(
        tmp_path_factory.mktemp("qwen3"),
        Qwen3Config,
        Qwen3ForCausalLM,
        layers=LAYERS,
        seed=0,
        head_dim=TINY_HEAD_DIM,
    )


@pytest.fixture(scope="session")
def baseline_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_baseline_root(tmp_path_factory.mktemp("baselines"))
