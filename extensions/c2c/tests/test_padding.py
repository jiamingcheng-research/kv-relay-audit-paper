from __future__ import annotations

import pytest

from kv_relay_audit_c2c.padding import right_padded


def test_padding_sits_on_the_right_at_position_zero_and_positions_can_start_later() -> None:
    padded = right_padded([(5, 6, 7), (8,)], pad_token_id=9, first_position=(10, 4))

    assert padded.input_ids == ((5, 6, 7), (8, 9, 9))
    assert padded.attention_mask == ((1, 1, 1), (1, 0, 0))
    assert padded.position_ids == ((10, 11, 12), (4, 0, 0))
    assert padded.lengths == (3, 1)
    with pytest.raises(ValueError, match="at least one token"):
        right_padded([(1,), ()], pad_token_id=0)
