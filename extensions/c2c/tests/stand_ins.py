"""A stand-in C2C checkout and projector directory, and the items the prompt tests read.

The stand-in projector keeps C2C's constructor and call shape: it adds a linear
image of the sender's key and value to the receiver's, one token at a time.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from kv_relay_audit.jsonl import read_json_lines
from kv_relay_audit.tasks.receiver_necessity import ReceiverItem, ReceiverNecessityTask
from kv_relay_audit.testing import TINY_HEAD_DIM as HEAD_DIM
from kv_relay_audit.testing import TINY_KV_HEADS as KV_HEADS

from kv_relay_audit_c2c.upstream import projector_class

REPO = Path(__file__).resolve().parents[3]
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


REGISTRY_DATASET = "receiver-necessity-qwen3.jsonl"
PROSE_DATASET = "receiver-necessity-prose-qwen3.jsonl"


def first_item(dataset: str) -> ReceiverItem:
    records = read_json_lines(REPO / "data" / dataset, limit=1)
    task = ReceiverNecessityTask(system_message=SYSTEM, parser_contract="qwen-thinking")
    return task.items(records, split="calibration")[0]


RECEIVER_LAYERS = 4
SENDER_LAYERS = 3
STAND_IN_PROJECTOR = """
import torch


class C2CProjector(torch.nn.Module):
    def __init__(self, source_dim, target_dim, source_num_heads, target_num_heads, dtype):
        super().__init__()
        self.target_num_heads = target_num_heads
        self.target_dim = target_dim
        width = (source_dim * source_num_heads, target_dim * target_num_heads)
        self.key = torch.nn.Linear(*width, dtype=dtype)
        self.value = torch.nn.Linear(*width, dtype=dtype)

    def _added(self, linear, source, target):
        batch, heads, rows, dim = source.shape
        flat = source.transpose(1, 2).reshape(batch, rows, heads * dim)
        image = linear(flat).view(batch, rows, self.target_num_heads, self.target_dim)
        return target + image.transpose(1, 2)

    def forward(self, source_kv, target_kv):
        return (
            self._added(self.key, source_kv[0], target_kv[0]),
            self._added(self.value, source_kv[1], target_kv[1]),
        )
"""
PROJECTOR_ARGUMENTS = {
    "source_dim": HEAD_DIM,
    "target_dim": HEAD_DIM,
    "source_num_heads": KV_HEADS,
    "target_num_heads": KV_HEADS,
}


def write_projectors(directory: Path, *, checkout: Path, alignment: bool = False) -> Path:
    """Projectors in the published layout: receiver layer i fuses the last-aligned sender layer."""
    final = directory / "final"
    final.mkdir(parents=True)
    model = {"include_response": False, "is_do_alignment": alignment, "mapping": "last_aligned"}
    (directory / "config.json").write_text(json.dumps({"model": model}))
    offset = SENDER_LAYERS - RECEIVER_LAYERS
    mapping = {
        str(layer): [[min(max(layer + offset, 0), SENDER_LAYERS - 1), layer]]
        for layer in range(RECEIVER_LAYERS)
    }
    (final / "projector_config.json").write_text(json.dumps({"0": {"1": mapping}}))
    projector = projector_class(checkout)
    dtype = {"__type__": "torch.dtype", "value": "bfloat16"}
    for index in range(RECEIVER_LAYERS):
        torch.manual_seed(100 + index)
        module = projector(**PROJECTOR_ARGUMENTS, dtype=torch.bfloat16)
        torch.save(module.state_dict(), final / f"projector_{index}.pt")
        payload = {"class": "C2CProjector", "init_args": PROJECTOR_ARGUMENTS | {"dtype": dtype}}
        (final / f"projector_{index}.json").write_text(json.dumps(payload))
    return directory


def write_baseline_root(root: Path) -> Path:
    """The C2C experiments' layout: ``C2C/`` and ``C2C_Fuser/qwen3_8b+qwen2.5_7b_Fuser``."""
    package = root / "C2C" / "rosetta" / "model"
    package.mkdir(parents=True)
    (package / "projector.py").write_text(STAND_IN_PROJECTOR)
    write_projectors(root / "C2C_Fuser" / "qwen3_8b+qwen2.5_7b_Fuser", checkout=root / "C2C")
    return root
