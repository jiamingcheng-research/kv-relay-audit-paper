# This file is a modified version of models.py from LatentMAS
# (https://github.com/Gen-Verse/LatentMAS, commit 9a9e4d33), Copyright the
# LatentMAS authors, licensed under the Apache License, Version 2.0.
# Changes: generation runs over an explicit cache state that carries the
# attention mask and per-example semantic positions; the
# relayed cache is copied before every append; the latent input is the last
# hidden state rescaled to the mean input-embedding norm; text decoding continues the
# semantic positions through the offset-aware model class and reports token
# ids, cap hits and time to first token, and can sample each example from
# its own generator.
"""Latent and text generation over a relayed cache."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
from transformers.cache_utils import DynamicCache
from transformers.generation.utils import GenerateDecoderOnlyOutput

from kv_relay_audit.backbone.decoding import GREEDY, canonical_token_ids, generation_stop
from kv_relay_audit.backbone.loading import Backbone
from kv_relay_audit.backbone.positions import (
    advance_position_ids,
    append_attention_mask,
    gather_last_active,
    semantic_position_ids,
)
from kv_relay_audit.cache.state import KVCacheState, full_dynamic_cache
from kv_relay_audit.contracts.experiment import Decoding, Sampling
from kv_relay_audit.relay.sampling import PerInstanceTopPSampler


def latent_target_norm(embedding: torch.nn.Embedding) -> torch.Tensor:
    """Mean L2 norm of the input-embedding rows, in float32."""
    return embedding.weight.detach().to(torch.float32).norm(dim=1).mean()


def _latent_input(hidden: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    """The next latent step's input embedding: ``hidden`` rescaled to ``target_norm``."""
    hidden_fp32 = hidden.to(torch.float32)
    norm = hidden_fp32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (hidden_fp32 * (target_norm / norm)).to(hidden.dtype)


@dataclass(frozen=True)
class _Continuation:
    """A block appended after a cache: the cache's copy, the mask over both, the block's
    physical cache positions, and the semantic positions it resumes from."""

    past_key_values: DynamicCache | None
    attention_mask: torch.Tensor
    cache_position: torch.Tensor
    next_position_ids: torch.Tensor
    semantic_position_offset: torch.Tensor


def _continue_after(
    cache_state: KVCacheState | None, block_mask: torch.Tensor, device: torch.device
) -> _Continuation:
    """Without a cache, a block starts at physical row and semantic position zero."""
    batch_size, block_width = block_mask.shape
    if cache_state is None:
        zeros = torch.zeros(batch_size, dtype=torch.long, device=device)
        return _Continuation(
            past_key_values=None,
            attention_mask=append_attention_mask(None, block_mask),
            cache_position=torch.arange(block_width, dtype=torch.long, device=device),
            next_position_ids=zeros,
            semantic_position_offset=zeros,
        )
    if cache_state.batch_size != batch_size:
        raise ValueError("cache state and prompt must have the same batch size")
    start = cache_state.physical_length
    return _Continuation(
        past_key_values=cache_state.appendable_cache(),
        attention_mask=append_attention_mask(cache_state.attention_mask, block_mask),
        cache_position=torch.arange(start, start + block_width, dtype=torch.long, device=device),
        next_position_ids=cache_state.next_position_ids,
        semantic_position_offset=cache_state.semantic_position_offset,
    )


@torch.no_grad()
def generate_latent(
    backbone: Backbone,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    latent_steps: int,
    latent_target_norm: torch.Tensor,
    cache_state: KVCacheState | None,
) -> KVCacheState:
    """Prefill the prompt and append latent rows without modifying ``cache_state``."""
    batch_size = input_ids.shape[0]
    block_mask = attention_mask
    continuation = _continue_after(cache_state, block_mask, backbone.device)
    attention_mask = continuation.attention_mask
    outputs = backbone.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=semantic_position_ids(block_mask, continuation.next_position_ids),
        cache_position=continuation.cache_position,
        past_key_values=continuation.past_key_values,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
    )
    past_key_values = full_dynamic_cache(outputs.past_key_values)
    next_position_ids = advance_position_ids(continuation.next_position_ids, block_mask)
    last_hidden = gather_last_active(outputs.hidden_states[-1], block_mask)

    for _ in range(latent_steps):
        cache_position = attention_mask.shape[1]
        attention_mask = append_attention_mask(
            attention_mask, attention_mask.new_ones((batch_size, 1))
        )
        outputs = backbone.model(
            inputs_embeds=_latent_input(last_hidden, latent_target_norm).unsqueeze(1),
            attention_mask=attention_mask,
            position_ids=next_position_ids[:, None],
            cache_position=torch.tensor([cache_position], dtype=torch.long, device=backbone.device),
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        past_key_values = full_dynamic_cache(outputs.past_key_values)
        next_position_ids = next_position_ids + 1
        last_hidden = outputs.hidden_states[-1][:, -1, :]

    return KVCacheState(
        past_key_values=past_key_values,
        attention_mask=attention_mask,
        next_position_ids=next_position_ids,
    )


class _FirstTokenTimer(StoppingCriteria):
    """Records when the first decoding step finishes; never stops generation."""

    def __init__(self) -> None:
        self.first_token_at: float | None = None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs: Any) -> bool:
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()
        return False


@dataclass(frozen=True)
class TextGeneration:
    text: str
    token_ids: tuple[int, ...]
    """Generated ids up to and including EOS, without padding."""
    cap_hit: bool


@dataclass(frozen=True)
class TextBatch:
    generations: tuple[TextGeneration, ...]
    ttft_sec: float | None
    """Seconds from the sampler's setup to the end of the first decoding step,
    prefill included; one value for the whole batch, whose rows decode in lockstep."""


def _sampling_kwargs(
    sampling: Sampling | None,
    sampling_seeds: Sequence[int] | None,
    batch_size: int,
    device: torch.device,
) -> Mapping[str, Any]:
    """The ``generate`` arguments for ``sampling``: greedy without it.

    Shared sampling sets only temperature and top-p, so every other warper,
    top-k among them, comes from the checkpoint's generation config;
    per-instance sampling turns those warpers off and samples top-p alone.
    """
    per_instance = sampling is not None and sampling.per_instance
    if (sampling_seeds is not None) != per_instance:
        raise ValueError("sampling_seeds must be given exactly when sampling per instance")
    if sampling is None:
        return GREEDY
    if sampling_seeds is None:
        return {"do_sample": True, "temperature": sampling.temperature, "top_p": sampling.top_p}
    if len(sampling_seeds) != batch_size:
        raise ValueError("sampling seeds must align with the generation batch")
    sampler = PerInstanceTopPSampler(
        sampling_seeds, temperature=sampling.temperature, top_p=sampling.top_p, device=device
    )
    return {**GREEDY, "logits_processor": LogitsProcessorList([sampler])}


@torch.no_grad()
def generate_text(
    backbone: Backbone,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    cache_state: KVCacheState | None,
    decoding: Decoding,
    sampling_seeds: Sequence[int] | None,
) -> TextBatch:
    """Decode text after ``cache_state``, continuing each example's semantic positions;
    without a cache, positions start at zero.

    ``sampling_seeds`` holds one seed per example when ``decoding`` samples
    per instance, and is None otherwise.

    Decoding stops at every EOS id of the checkpoint's generation config, while
    the token ids and the cap hit count only the tokenizer's EOS and the text
    decodes the whole generated row. HLFR's greedy decoder instead trims and
    caps with the full EOS set and decodes only the trimmed ids.
    """
    batch_size, prompt_width = input_ids.shape
    continuation = _continue_after(cache_state, attention_mask, backbone.device)
    timer = _FirstTokenTimer()
    generation_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": continuation.attention_mask,
        "max_new_tokens": decoding.max_new_tokens,
        "pad_token_id": backbone.tokenizer.pad_token_id,
        "return_dict_in_generate": True,
        "output_scores": False,
        "past_key_values": continuation.past_key_values,
        "cache_position": continuation.cache_position,
        "stopping_criteria": StoppingCriteriaList([timer]),
        "semantic_position_offset": continuation.semantic_position_offset,
    }
    started_at = time.perf_counter()
    generation_kwargs.update(
        _sampling_kwargs(decoding.sampling, sampling_seeds, batch_size, backbone.device)
    )
    outputs = backbone.model.generate(**generation_kwargs)
    if not isinstance(outputs, GenerateDecoderOnlyOutput):
        raise TypeError(f"expected GenerateDecoderOnlyOutput, got {type(outputs).__name__}")
    eos_token_id = backbone.tokenizer.eos_token_id
    eos_token_ids = () if eos_token_id is None else (eos_token_id,)
    generations = []
    for generated_ids in outputs.sequences[:, prompt_width:].cpu():
        token_ids = canonical_token_ids(
            generated_ids, eos_token_ids=eos_token_ids, pad_token_id=backbone.tokenizer.pad_token_id
        )
        generations.append(
            TextGeneration(
                text=backbone.tokenizer.decode(generated_ids, skip_special_tokens=True).strip(),
                token_ids=token_ids,
                cap_hit=generation_stop(
                    token_ids, eos_token_ids=eos_token_ids, max_new_tokens=decoding.max_new_tokens
                ).cap_hit,
            )
        )
    return TextBatch(
        generations=tuple(generations),
        ttft_sec=None if timer.first_token_at is None else timer.first_token_at - started_at,
    )
