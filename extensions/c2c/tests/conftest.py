from __future__ import annotations

from pathlib import Path

import pytest
from kv_relay_audit.testing import save_tiny_checkpoint
from transformers.models.qwen2 import Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

from tests.stand_ins import HEAD_DIM, RECEIVER_LAYERS, SENDER_LAYERS, write_baseline_root


@pytest.fixture(scope="session")
def receiver_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tiny_checkpoint(
        tmp_path_factory.mktemp("receiver"),
        Qwen3Config,
        Qwen3ForCausalLM,
        layers=RECEIVER_LAYERS,
        seed=RECEIVER_LAYERS,
        head_dim=HEAD_DIM,
    )


@pytest.fixture(scope="session")
def sender_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tiny_checkpoint(
        tmp_path_factory.mktemp("sender"),
        Qwen2Config,
        Qwen2ForCausalLM,
        layers=SENDER_LAYERS,
        seed=SENDER_LAYERS,
        head_dim=HEAD_DIM,
    )


@pytest.fixture(scope="session")
def baseline_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_baseline_root(tmp_path_factory.mktemp("baselines"))
