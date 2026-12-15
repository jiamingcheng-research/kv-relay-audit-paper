"""The bolt-on slots against the archived runner's: construction, rotation, injection
and the random-token draws."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from kv_relay_audit.hlfr.slots import (
    append_slots,
    dense_slots,
    random_token_slots,
    random_token_vocabulary,
    rotate_within_batch,
)
from tests.oracles import paper_run_hlfr as paper


def test_slots_are_built_rotated_and_appended_as_the_paper_ran_them() -> None:
    generator = torch.Generator().manual_seed(0)
    embedding = torch.nn.Embedding(40, 8).to(torch.bfloat16)
    token_ids = torch.randint(40, (3, 12, 8), generator=generator)
    scores = torch.randn((3, 12, 8), generator=generator)
    counts = (12, 5, 1)

    with torch.no_grad():
        slots = dense_slots(
            token_ids=token_ids,
            scores=scores,
            generated_token_counts=counts,
            embedding=embedding,
            slot_count=4,
        )
        expected = paper.build_dense_slots(
            suppressed_token_ids=token_ids,
            suppressed_scores=scores,
            generated_token_counts=counts,
            embedding=embedding,
            slot_count=4,
        )
        assert torch.equal(slots, expected)

        ids = ("a", "b", "c")
        rotated, sources = rotate_within_batch(slots, ids)
        expected_rotated, expected_sources = paper.rotate_within_batch(slots, ids)
        assert torch.equal(rotated, expected_rotated)
        assert sources == expected_sources == ("b", "c", "a")

        input_ids = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10], [0, 3, 4, 5]])
        mask = (input_ids != 0).long()
        appended = append_slots(
            input_ids=input_ids, attention_mask=mask, embedding=embedding, slots=slots
        )
        expected_appended = paper.append_slots(
            input_ids=input_ids, attention_mask=mask, embedding=embedding, slots=slots
        )
        assert all(map(torch.equal, appended, expected_appended))


def test_right_padded_editor_prompts_are_rejected() -> None:
    embedding = torch.nn.Embedding(10, 4)
    with pytest.raises(ValueError, match="left-padded"):
        append_slots(
            input_ids=torch.tensor([[1, 2, 0]]),
            attention_mask=torch.tensor([[1, 1, 0]]),
            embedding=embedding,
            slots=torch.zeros((1, 2, 4)),
        )


def test_random_token_slots_draw_what_the_paper_drew(tiny_qwen3: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(tiny_qwen3, use_fast=True)
    embedding = torch.nn.Embedding(len(tokenizer), 8)
    ours = torch.Generator().manual_seed(42)
    theirs = torch.Generator().manual_seed(42)
    vocabulary = random_token_vocabulary(tokenizer, embedding)
    for _ in range(2):
        slots = random_token_slots(
            vocabulary=vocabulary, embedding=embedding, batch_size=3, slot_count=16, generator=ours
        )
        token_ids, embeddings = paper.random_token_slots(
            tokenizer=tokenizer, embedding=embedding, batch_size=3, slot_count=16, generator=theirs
        )
        assert torch.equal(slots.token_ids, token_ids)
        assert torch.equal(slots.embeddings, embeddings)
        assert not set(token_ids.flatten().tolist()) & set(tokenizer.all_special_ids)
