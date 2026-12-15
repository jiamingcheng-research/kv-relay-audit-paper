"""The continuous slots the editor reads after its prompt.

A hidden slot is the softmax-weighted mean of the editor's input embeddings of the
tokens the critic ranked just below its chosen token at one decoding step, rescaled
to the weighted mean norm of those embeddings; the slots sample the critic's steps
evenly from first to last.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import LogitsProcessor, PreTrainedTokenizerBase

from kv_relay_audit.backbone.positions import append_attention_mask
from kv_relay_audit.contracts.donors import cyclic_donors


class SuppressedAlternatives(LogitsProcessor):
    """Records, at every decoding step, the ``count`` tokens ranked after the top one and
    their scores; the scores pass through unchanged."""

    def __init__(self, count: int) -> None:
        self.count = count
        self._token_ids: list[torch.Tensor] = []
        self._scores: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[-1] <= self.count:
            raise ValueError(f"the vocabulary has no {self.count} alternatives to the top token")
        values, token_ids = torch.topk(scores, k=self.count + 1, dim=-1)
        self._token_ids.append(token_ids[:, 1:].detach().to("cpu"))
        self._scores.append(values[:, 1:].detach().to(device="cpu", dtype=torch.float32))
        return scores

    def traces(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Token ids and scores, each ``[batch, steps, count]``."""
        if not self._token_ids:
            raise RuntimeError("generation ran no decoding step")
        return torch.stack(self._token_ids, dim=1), torch.stack(self._scores, dim=1)


def uniform_step_indices(step_count: int, slot_count: int) -> tuple[int, ...]:
    if step_count <= 0:
        raise ValueError("the critic generated no tokens")
    if slot_count == 1:
        return (step_count - 1,)
    return tuple(round(slot * (step_count - 1) / (slot_count - 1)) for slot in range(slot_count))


@torch.no_grad()
def dense_slots(
    *,
    token_ids: torch.Tensor,
    scores: torch.Tensor,
    generated_token_counts: tuple[int, ...],
    embedding: torch.nn.Embedding,
    slot_count: int,
) -> torch.Tensor:
    """``[batch, slot_count, hidden]`` slots from the critic's suppressed-alternative
    traces; steps after an example's EOS are never sampled."""
    recorded_steps = token_ids.shape[1]
    rows = [
        torch.tensor(
            uniform_step_indices(min(generated, recorded_steps), slot_count), dtype=torch.long
        )
        for generated in generated_token_counts
    ]
    selected_ids = torch.stack(
        [token_ids[row].index_select(0, steps) for row, steps in enumerate(rows)]
    )
    selected_scores = torch.stack(
        [scores[row].index_select(0, steps) for row, steps in enumerate(rows)]
    )
    device = embedding.weight.device
    alternatives = embedding(selected_ids.to(device))
    weights = torch.softmax(selected_scores.to(device=device, dtype=torch.float32), dim=-1).to(
        alternatives.dtype
    )
    slots = (alternatives * weights.unsqueeze(-1)).sum(dim=-2)
    target_norms = (alternatives.to(torch.float32).norm(dim=-1) * weights.to(torch.float32)).sum(
        dim=-1, keepdim=True
    )
    slot_norms = slots.to(torch.float32).norm(dim=-1, keepdim=True).clamp_min(1e-6)
    slots = slots * (target_norms / slot_norms).to(slots.dtype)
    if not torch.isfinite(slots).all():
        raise RuntimeError("the slots contain non-finite values")
    return slots


@torch.no_grad()
def append_slots(
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    embedding: torch.nn.Embedding,
    slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The left-padded prompts' embeddings followed by each example's slots, and the
    attention mask extended over them."""
    expected_mask = (
        torch.arange(attention_mask.shape[1], device=attention_mask.device)
        >= (attention_mask.shape[1] - attention_mask.sum(dim=1, keepdim=True))
    ).to(attention_mask.dtype)
    if not torch.equal(attention_mask, expected_mask):
        raise ValueError("the editor prompts must be left-padded")
    prompt_embeddings = embedding(input_ids)
    inputs_embeds = torch.cat([prompt_embeddings, slots.to(prompt_embeddings.dtype)], dim=1)
    slot_mask = attention_mask.new_ones((attention_mask.shape[0], slots.shape[1]))
    return inputs_embeds, append_attention_mask(attention_mask, slot_mask)


def rotate_within_batch(
    slots: torch.Tensor, example_ids: tuple[str, ...]
) -> tuple[torch.Tensor, tuple[str, ...]]:
    """Each example takes the next example's slots; the last takes the first's."""
    sources = cyclic_donors(len(example_ids)).sources
    return (
        slots.index_select(0, torch.tensor(sources, device=slots.device)),
        tuple(example_ids[source] for source in sources),
    )


@dataclass(frozen=True)
class RandomTokenSlots:
    token_ids: torch.Tensor
    """``[batch, slot_count]``."""
    embeddings: torch.Tensor


def random_token_vocabulary(
    tokenizer: PreTrainedTokenizerBase, embedding: torch.nn.Embedding
) -> torch.Tensor:
    """The ids the random tokens are drawn from, ascending: the vocabulary without its
    special tokens."""
    special = set(tokenizer.all_special_ids)
    return torch.tensor(
        sorted(
            {
                token_id
                for token_id in tokenizer.get_vocab().values()
                if 0 <= token_id < embedding.num_embeddings and token_id not in special
            }
        ),
        dtype=torch.long,
    )


@torch.no_grad()
def random_token_slots(
    *,
    vocabulary: torch.Tensor,
    embedding: torch.nn.Embedding,
    batch_size: int,
    slot_count: int,
    generator: torch.Generator,
) -> RandomTokenSlots:
    """Input embeddings of tokens drawn uniformly from ``vocabulary``."""
    token_ids = vocabulary[
        torch.randint(len(vocabulary), (batch_size, slot_count), generator=generator)
    ]
    embeddings = embedding(token_ids.to(embedding.weight.device))
    return RandomTokenSlots(token_ids=token_ids, embeddings=embeddings)
