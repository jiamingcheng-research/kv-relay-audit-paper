"""Per-example top-p sampling for batched generation.

Each example draws from its own generator, seeded by ``receiver_sampling_seed``,
so an example's tokens do not depend on its batch or row.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from transformers import LogitsProcessor

from kv_relay_audit.contracts.experiment import Sampling
from kv_relay_audit.seeds import receiver_sampling_seed


def sampling_seeds(
    sampling: Sampling | None, receiver_seed: int, example_ids: Sequence[str]
) -> tuple[int, ...] | None:
    """The per-example seeds ``sampling`` decodes with, or None when it shares one generator."""
    if sampling is None or not sampling.per_instance:
        return None
    return tuple(receiver_sampling_seed(receiver_seed, example_id) for example_id in example_ids)


class PerInstanceTopPSampler(LogitsProcessor):
    """Samples each row's next token and forces it by masking every other logit.

    One generator per row lives on ``device``, seeded at construction, and
    advances with every decoding step.
    """

    def __init__(
        self, seeds: Sequence[int], *, temperature: float, top_p: float, device: torch.device
    ) -> None:
        if not seeds:
            raise ValueError("per-instance sampling needs at least one seed")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        self._temperature = temperature
        self._top_p = top_p
        self._generators = tuple(torch.Generator(device=device).manual_seed(seed) for seed in seeds)
        self._device = self._generators[0].device

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if scores.ndim != 2 or scores.shape[0] != len(self._generators):
            raise ValueError("sampling seeds must align with the generation batch")
        if scores.device != self._device:
            raise ValueError(f"scores are on {scores.device}, the generators on {self._device}")
        warped = scores / self._temperature
        sorted_logits, sorted_indices = torch.sort(warped, descending=True, dim=-1)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cumulative > self._top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(warped, float("-inf"))
        filtered.scatter_(1, sorted_indices, sorted_logits)
        probabilities = torch.softmax(filtered, dim=-1)
        selected = torch.stack(
            [
                torch.multinomial(probabilities[index], 1, generator=generator)
                for index, generator in enumerate(self._generators)
            ]
        )
        forced = torch.full_like(scores, float("-inf"))
        forced.scatter_(1, selected, 0.0)
        return forced
