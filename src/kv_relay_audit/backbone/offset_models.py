"""Decoders that continue each example's semantic positions after a relayed cache.

Stock generation derives positions from the physical mask, which restarts an
example's rotary frame whenever cache rows were dropped or padded. Here each
example's positions are its active-row count shifted by
``semantic_position_offset``.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import GenerationMixin
from transformers.cache_utils import Cache
from transformers.models.mistral.modeling_mistral import MistralForCausalLM
from transformers.models.phi3.modeling_phi3 import Phi3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from kv_relay_audit.backbone.positions import semantic_position_ids


def offset_position_ids(
    attention_mask: torch.Tensor,
    semantic_position_offset: torch.Tensor,
    current_input_length: int,
) -> torch.Tensor:
    if current_input_length <= 0 or current_input_length > attention_mask.shape[1]:
        raise ValueError("current_input_length must fall within the mask width")
    position_ids = semantic_position_ids(attention_mask, semantic_position_offset)
    return position_ids[:, -current_input_length:].contiguous()


class SemanticPositionMixin(GenerationMixin):
    """Stock generation inputs, with positions replaced by the semantic ones."""

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        *,
        semantic_position_offset: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs.pop("position_ids", None)
        model_inputs = super().prepare_inputs_for_generation(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )
        if semantic_position_offset is None or attention_mask is None:
            raise ValueError("relay decoding needs semantic_position_offset and attention_mask")
        current_input = model_inputs.get("inputs_embeds")
        if current_input is None:
            current_input = model_inputs["input_ids"]
        model_inputs["position_ids"] = offset_position_ids(
            attention_mask, semantic_position_offset, current_input.shape[1]
        )
        return model_inputs


class OffsetAwareQwen3ForCausalLM(SemanticPositionMixin, Qwen3ForCausalLM):
    pass


class OffsetAwareMistralForCausalLM(SemanticPositionMixin, MistralForCausalLM):
    pass


class OffsetAwarePhi3ForCausalLM(SemanticPositionMixin, Phi3ForCausalLM):
    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        use_cache: bool = True,
        logits_to_keep: int | None = None,
        *,
        semantic_position_offset: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """The mixin's inputs, unchanged.

        Phi3 declares positional parameters the mixin does not, so the class
        restates Phi3's signature to stay substitutable for both bases.
        """
        return super().prepare_inputs_for_generation(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            semantic_position_offset=semantic_position_offset,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )
