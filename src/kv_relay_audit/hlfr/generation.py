"""Greedy decoding from token ids or from input embeddings, for one batch."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from transformers import LogitsProcessor, LogitsProcessorList
from transformers.generation.utils import GenerateDecoderOnlyOutput

from kv_relay_audit.backbone.decoding import GREEDY, canonical_token_ids, generation_stop
from kv_relay_audit.backbone.loading import Backbone
from kv_relay_audit.contracts.hlfr import Generation


@dataclass(frozen=True)
class GreedyBatch:
    generations: tuple[Generation, ...]
    wall_sec: float


def _eos_token_ids(backbone: Backbone) -> tuple[int, ...]:
    """Every EOS id of the checkpoint's generation config; Qwen3 has two."""
    config = backbone.model.generation_config
    eos = None if config is None else config.eos_token_id
    eos_ids = (eos,) if isinstance(eos, int) else tuple(eos or ())
    if not eos_ids:
        raise ValueError(f"{backbone.spec.model} has no EOS token in its generation config")
    return eos_ids


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def generate_greedy(
    backbone: Backbone,
    *,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    input_tokens: Sequence[int],
    input_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    logits_processor: LogitsProcessor | None = None,
) -> GreedyBatch:
    """Decode after left-padded ``input_ids`` or ``inputs_embeds``, positions counted from
    the attention mask."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("decode from token ids or from embeddings, exactly one")
    pad_token_id = backbone.tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError(f"{backbone.spec.model}'s tokenizer has no pad token")
    eos_token_ids = _eos_token_ids(backbone)
    kwargs: dict[str, Any] = {
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": pad_token_id,
        "eos_token_id": list(eos_token_ids),
        "return_dict_in_generate": True,
        "output_scores": False,
        "use_cache": True,
        "semantic_position_offset": torch.zeros(
            attention_mask.shape[0], dtype=torch.long, device=attention_mask.device
        ),
        **GREEDY,
    }
    if input_ids is not None:
        kwargs["input_ids"] = input_ids
        prompt_width = input_ids.shape[1]
    else:
        kwargs["inputs_embeds"] = inputs_embeds
        prompt_width = 0
    if logits_processor is not None:
        kwargs["logits_processor"] = LogitsProcessorList([logits_processor])

    _synchronize(backbone.device)
    started_at = time.perf_counter()
    outputs = backbone.model.generate(**kwargs)
    _synchronize(backbone.device)
    wall_sec = time.perf_counter() - started_at
    if not isinstance(outputs, GenerateDecoderOnlyOutput):
        raise TypeError(f"expected GenerateDecoderOnlyOutput, got {type(outputs).__name__}")

    generations = []
    for generated, prompt_tokens in zip(
        outputs.sequences[:, prompt_width:].cpu(), input_tokens, strict=True
    ):
        token_ids = canonical_token_ids(
            generated, eos_token_ids=eos_token_ids, pad_token_id=pad_token_id
        )
        generations.append(
            Generation(
                text=backbone.tokenizer.decode(list(token_ids), skip_special_tokens=True).strip(),
                token_ids=token_ids,
                input_tokens=prompt_tokens,
                cap_hit=generation_stop(
                    token_ids, eos_token_ids=eos_token_ids, max_new_tokens=max_new_tokens
                ).cap_hit,
            )
        )
    return GreedyBatch(generations=tuple(generations), wall_sec=wall_sec)
