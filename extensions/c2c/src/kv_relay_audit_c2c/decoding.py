# The top-p draw in this file is a modified version of sample_token from
# rosetta/model/sampling.py of C2C (https://github.com/thu-nics/C2C, commit
# 113c3a9b), Copyright the C2C authors, licensed under the Apache License,
# Version 2.0. Changes: each example draws from its own torch.Generator, one row
# at a time; the greedy and top-k paths are removed; the mask multiplies as a
# boolean, keeping the probabilities' dtype.
"""The receiver's terminal prefill and its sampled continuation.

The terminal turn is prefilled on the arm's cache after the carrier, positions
continuing from each row's carrier length. Decoding then feeds one token per step;
a row that has emitted EOS is fed padding, masked out, until every row has
finished or the cap is reached.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from kv_relay_audit.contracts.experiment import Sampling
from kv_relay_audit.seeds import receiver_sampling_seed
from transformers import PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import PreTrainedModel

from kv_relay_audit_c2c.padding import Padded, right_padding_mask


def _draw(logits: torch.Tensor, sampling: Sampling, generator: torch.Generator) -> torch.Tensor:
    probabilities = torch.softmax(logits / sampling.temperature, dim=-1)
    if sampling.top_p >= 1.0:
        return torch.multinomial(probabilities, num_samples=1, generator=generator).squeeze(0)
    ordered, order = torch.sort(probabilities, descending=True)
    keep = torch.cumsum(ordered, dim=-1) <= sampling.top_p
    keep[0] = True
    ordered = ordered * keep
    ordered = ordered / ordered.sum()
    return order[torch.multinomial(ordered, num_samples=1, generator=generator)].squeeze(0)


@dataclass(frozen=True)
class Continuation:
    token_ids: tuple[int, ...]
    """Up to and including EOS."""
    text: str
    ended_with_eos: bool
    cap_hit: bool
    sampling_seed: int


def _tensor(rows: tuple[tuple[int, ...], ...], device: torch.device) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long, device=device)


def prefill(model: PreTrainedModel, padded: Padded) -> DynamicCache:
    device = model.device
    with torch.inference_mode():
        output = model(
            input_ids=_tensor(padded.input_ids, device),
            attention_mask=_tensor(padded.attention_mask, device),
            position_ids=_tensor(padded.position_ids, device),
            use_cache=True,
            return_dict=True,
            logits_to_keep=1,
        )
    return output.past_key_values


def dynamic_cache(layers: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    cache = DynamicCache()
    for index, (key, value) in enumerate(layers):
        cache.update(key, value, index)
    return cache


def _prefill_terminal(
    model: PreTrainedModel,
    *,
    cache: DynamicCache,
    carrier_lengths: Sequence[int],
    terminal: Padded,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's logits after its last terminal token, and the attention mask over the
    carrier and the terminal turn."""
    device = model.device
    attention_mask = torch.cat(
        (
            _tensor(right_padding_mask(carrier_lengths), device),
            _tensor(terminal.attention_mask, device),
        ),
        dim=1,
    )
    logits = _cached_logits(
        model,
        cache,
        input_ids=_tensor(terminal.input_ids, device),
        attention_mask=attention_mask,
        position_ids=_tensor(terminal.position_ids, device),
    )
    last = torch.tensor([length - 1 for length in terminal.lengths], device=device)
    return logits[torch.arange(len(terminal.lengths), device=device), last], attention_mask


def _cached_logits(
    model: PreTrainedModel,
    cache: DynamicCache,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    with torch.inference_mode():
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        ).logits


def continue_terminal(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    cache: DynamicCache,
    carrier_lengths: Sequence[int],
    terminal: Padded,
    example_ids: Sequence[str],
    seed: int,
    sampling: Sampling,
    max_new_tokens: int,
) -> tuple[Continuation, ...]:
    """Every row draws from its own generator at every step, finished or not."""
    device = model.device
    seeds = tuple(receiver_sampling_seed(seed, example_id) for example_id in example_ids)
    generators = [torch.Generator(device=device).manual_seed(value) for value in seeds]
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    logits, attention_mask = _prefill_terminal(
        model, cache=cache, carrier_lengths=carrier_lengths, terminal=terminal
    )
    rows = range(len(seeds))
    next_position = [
        carried + prompted
        for carried, prompted in zip(carrier_lengths, terminal.lengths, strict=True)
    ]
    generated: list[list[int]] = [[] for _ in rows]
    finished = [False] * len(seeds)
    for step in range(max_new_tokens):
        tokens = torch.stack(
            [_draw(logits[row], sampling, generators[row]) for row in rows]
        ).tolist()
        for row in rows:
            if not finished[row]:
                generated[row].append(tokens[row])
                finished[row] = tokens[row] == eos
        if all(finished) or step + 1 == max_new_tokens:
            break
        attention_mask = torch.cat(
            (attention_mask, torch.tensor([[int(not done)] for done in finished], device=device)),
            dim=1,
        )
        feed = tuple((pad if finished[row] else tokens[row],) for row in rows)
        positions = tuple((0 if finished[row] else next_position[row] + step,) for row in rows)
        logits = _cached_logits(
            model,
            cache,
            input_ids=_tensor(feed, device),
            attention_mask=attention_mask,
            position_ids=_tensor(positions, device),
        )[:, -1]
    return tuple(
        Continuation(
            token_ids=tuple(tokens),
            text=tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            ended_with_eos=finished[row],
            cap_hit=len(tokens) == max_new_tokens and not finished[row],
            sampling_seed=seeds[row],
        )
        for row, tokens in enumerate(generated)
    )
