from __future__ import annotations

import pytest
import torch
from kv_relay_audit.contracts.experiment import Sampling

from kv_relay_audit_c2c.decoding import _draw


@pytest.mark.parametrize(
    ("top_p", "weights", "tokens"),
    [
        (1.0, [0.15, 0.50, 0.05, 0.30], [0, 1, 2, 3]),
        (0.85, [0.625, 0.375, 0.0, 0.0], [1, 3, 0, 2]),
        (0.35, [1.0, 0.0, 0.0, 0.0], [1, 3, 0, 2]),
    ],
)
def test_draw_keeps_the_top_token_but_excludes_the_token_crossing_top_p(
    top_p: float, weights: list[float], tokens: list[int]
) -> None:
    logits = 2 * torch.tensor([0.15, 0.50, 0.05, 0.30]).log()
    sampling = Sampling(temperature=2.0, top_p=top_p)
    generator = torch.Generator().manual_seed(42)
    reference = torch.Generator().manual_seed(42)
    probabilities = torch.tensor(weights)
    for _ in range(16):
        position = torch.multinomial(probabilities, 1, generator=reference)
        token = _draw(logits, sampling, generator)
        assert token.item() == tokens[int(position.item())]
