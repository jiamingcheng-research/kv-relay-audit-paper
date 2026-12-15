# This file is a modified version of models.py from LatentMAS
# (https://github.com/Gen-Verse/LatentMAS, commit 9a9e4d33), Copyright the
# LatentMAS authors, licensed under the Apache License, Version 2.0.
# Changes: loading takes a backbone spec with a pinned revision and dtype and
# an offset-aware model class; the vLLM engine, the second Hugging Face model
# and the latent realignment are removed from loading.
"""Load a backbone: the offset-aware model, its tokenizer and its spec."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from kv_relay_audit.backbone.offset_models import (
    OffsetAwareMistralForCausalLM,
    OffsetAwarePhi3ForCausalLM,
    OffsetAwareQwen3ForCausalLM,
)
from kv_relay_audit.chat import ChatMessage
from kv_relay_audit.contracts.experiment import BackboneFamily, BackboneSpec

RelayModel = (
    OffsetAwareQwen3ForCausalLM | OffsetAwareMistralForCausalLM | OffsetAwarePhi3ForCausalLM
)
"""The model classes the relay decodes with, one per supported backbone family."""

MODEL_CLASSES: dict[BackboneFamily, type[RelayModel]] = {
    "qwen3": OffsetAwareQwen3ForCausalLM,
    "mistral": OffsetAwareMistralForCausalLM,
    "phi3": OffsetAwarePhi3ForCausalLM,
}


@dataclass(frozen=True)
class Backbone:
    model: RelayModel
    tokenizer: PreTrainedTokenizerBase
    spec: BackboneSpec

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def input_embedding(self) -> torch.nn.Embedding:
        embedding = self.model.get_input_embeddings()
        if not isinstance(embedding, torch.nn.Embedding):
            raise TypeError(f"expected an Embedding input layer, got {type(embedding).__name__}")
        return embedding

    def render_chat(self, messages: list[ChatMessage]) -> str:
        template_variables: dict[str, Any] = dict(self.spec.chat_template_kwargs)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_variables
        )
        if not isinstance(prompt, str):
            raise TypeError("the chat template must render to a string")
        return prompt

    def encode(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Left-padded ``input_ids`` and ``attention_mask`` on the model device."""
        encoded = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        )
        return encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)


def _ensure_pad_token(tokenizer: PreTrainedTokenizerBase) -> None:
    """Pad with EOS when the tokenizer has no pad token."""
    if tokenizer.pad_token_id is not None:
        return
    if tokenizer.eos_token is None:
        raise ValueError("the tokenizer has neither a pad token nor an EOS token to pad with")
    tokenizer.pad_token = tokenizer.eos_token


def load_backbone(spec: BackboneSpec, device: torch.device) -> Backbone:
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model, use_fast=True, revision=spec.revision, **spec.tokenizer_kwargs
    )
    _ensure_pad_token(tokenizer)
    tokenizer.padding_side = "left"
    if tokenizer.eos_token_id is not None and type(tokenizer.eos_token_id) is not int:
        raise TypeError("tokenizer eos_token_id must be an integer or None")
    model = MODEL_CLASSES[spec.family].from_pretrained(
        spec.model, revision=spec.revision, dtype=spec.dtype
    )
    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    model.eval()
    model.config.use_cache = True
    return Backbone(model=model, tokenizer=tokenizer, spec=spec)
