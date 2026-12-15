from __future__ import annotations

import pytest
import torch

from kv_relay_audit_kvcomm.runner import _generated_token_ids


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        ([], []),
        ([0, 7, 0], [0, 7, 0]),
        ([2, 0], [2]),
        ([7, 0, 2, 5, 2, 0], [7, 0, 2]),
    ],
)
def test_only_the_first_eos_ends_the_sequence(tokens: list[int], expected: list[int]) -> None:
    sequence = torch.tensor([7, 2, *tokens])
    assert _generated_token_ids(sequence, prompt_length=2, eos_token_id=2) == tuple(expected)
