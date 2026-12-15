"""A stand-in KVComm checkout.

The stand-in ``CVCommunicator`` keeps KVComm's constructor, its layer selection
and its ``generate`` call shape; it decodes greedily and records every call.
Its ``eval.py`` defines the four QA constants among unrelated statements.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LAYERS = 4
STAND_IN_EVAL = """
import wandb

QA_INSTRUCTION = "Answer from the context."
SKTLINE_QA_MSG_TEMPLATE = "I: {instruction} C: {context} Q: {question}"
COMMUNICATION_QA_MSG_TEMPLATE_A = "I: {instruction} C: {context}"
COMMUNICATION_QA_MSG_TEMPLATE_B = "I: {instruction} Q: {question}"
MATH_INSTRUCTION = "Answer the math problem."


def main():
    raise SystemExit("never run")
"""
STAND_IN_MODELS = """
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache

CALLS = []


class CVCommunicator(torch.nn.Module):
    def __init__(
        self,
        model_A,
        model_B,
        layer_from,
        layer_to,
        top_layers=0.0,
        layers_list=[],
        apply_attn_tracer=False,
        shift_back=False,
    ):
        super().__init__()
        self.A = model_A
        self.B = model_B
        self.layers_list = layers_list
        CALLS.append(
            {
                "layer_from": layer_from,
                "layer_to": layer_to,
                "top_layers": top_layers,
                "layers_list": list(layers_list),
                "apply_attn_tracer": apply_attn_tracer,
                "shift_back": shift_back,
            }
        )

    @property
    def device(self):
        return self.B.device

    def prepare_key_cache(self, past_key_values):
        prepared = DynamicCache()
        for index, (key, value) in enumerate(past_key_values.to_legacy_cache()):
            if not (index in self.layers_list or index == 0):
                key, value = key[:, :, :1], value[:, :, :1]
            prepared.update(key, value, index)
        return prepared

    def generate(self, input_ids, *, out_A_past_key_values, max_new_tokens, eos_token_id, **kwargs):
        cache = self.prepare_key_cache(out_A_past_key_values)
        layers = cache.to_legacy_cache()
        CALLS.append(
            {
                "max_new_tokens": max_new_tokens,
                "eos_token_id": eos_token_id,
                "kwargs": sorted(kwargs),
                "temperature": kwargs["temperature"],
                "top_p": kwargs["top_p"],
                "lengths": [key.shape[-2] for key, _ in layers],
                "communicated_nonzero": any(bool(key.ne(0).any()) for key, _ in layers),
            }
        )
        tokens, step = input_ids, input_ids
        for _ in range(max_new_tokens):
            logits = self.B(input_ids=step, past_key_values=cache).logits[:, -1]
            step = logits.argmax(-1, keepdim=True)
            tokens = torch.cat([tokens, step], dim=1)
            if int(step) == eos_token_id:
                break
        return SimpleNamespace(sequences=tokens)
"""


def write_baseline_root(root: Path) -> Path:
    """The KVComm experiment's layout: ``KVComm-ICLR/`` with ``eval.py`` and ``models.py``."""
    checkout = root / "KVComm-ICLR"
    checkout.mkdir(parents=True)
    (checkout / "eval.py").write_text(STAND_IN_EVAL)
    (checkout / "models.py").write_text(STAND_IN_MODELS)
    return root
