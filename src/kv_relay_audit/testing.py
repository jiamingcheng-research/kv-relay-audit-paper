"""Byte-level tokenizers and tiny CPU checkpoints for tests of the real model-loading paths."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PretrainedConfig, PreTrainedModel
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

TINY_HEAD_DIM = 8
TINY_KV_HEADS = 2
_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

ConfigT = TypeVar("ConfigT", bound=PretrainedConfig)


def byte_tokenizer() -> PreTrainedTokenizerFast:
    """One token per byte, no merges, so a rendered prefix tokenizes as a token prefix."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={byte: i for i, byte in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=_CHAT_TEMPLATE,
    )


def save_tiny_checkpoint(
    directory: Path,
    config_class: Callable[..., ConfigT],
    model_class: Callable[[ConfigT], PreTrainedModel],
    *,
    layers: int,
    seed: int,
    surplus_embedding_rows: int = 0,
    **config_options: int | None,
) -> Path:
    """Save a seeded bfloat16 checkpoint and its tokenizer for ``from_pretrained``."""
    tokenizer = byte_tokenizer()
    config = config_class(
        vocab_size=len(tokenizer) + surplus_embedding_rows,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=TINY_KV_HEADS,
        max_position_embeddings=8192,
        tie_word_embeddings=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        **config_options,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = model_class(config).to(torch.bfloat16)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory
