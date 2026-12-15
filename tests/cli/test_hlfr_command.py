"""The bolt-on commands: the experiment's ledger, the follow-up's ledger and what each checks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kv_relay_audit.backbone.loading import load_backbone
from kv_relay_audit.contracts.hlfr import (
    HLFRExperimentRecord,
    RandomTokenRecord,
    load_hlfr_experiment,
)
from kv_relay_audit.hlfr.runner import hlfr_experiment_batches, require_shared_vocabulary
from kv_relay_audit.jsonl import read_jsonl
from tests.support.commands import HLFRLedgers


def test_the_commands_write_the_experiment_and_its_follow_up(
    hlfr_run: HLFRLedgers,
) -> None:

    records = read_jsonl(hlfr_run.hlfr, HLFRExperimentRecord)
    ids = [f"gsm8k-train-{position}" for position in range(2, 12)]
    assert [record.identity.example_id for record in records] == ids
    assert [record.identity.batch_index for record in records] == [0] * 5 + [1] * 5
    assert records[3].gold == "1000"
    assert [record.conditions["hidden"].slot_source_example_id for record in records] == ids
    assert [record.conditions["shuffled"].slot_source_example_id for record in records] == [
        *ids[1:5],
        ids[0],
        *ids[6:10],
        ids[5],
    ]
    for record in records:
        slot_prompts = {
            record.conditions[condition].generation.input_tokens
            for condition in ("null", "hidden", "shuffled")
        }
        assert len(slot_prompts) == 1
        assert record.conditions["visible"].generation.input_tokens not in slot_prompts
    random_token = read_jsonl(hlfr_run.follow_up, RandomTokenRecord)
    assert [record.identity.example_id for record in random_token] == ids
    assert {len(record.prefix_token_ids) for record in random_token} == {16}


def test_the_follow_up_needs_whole_batches_of_the_same_experiment(
    hlfr_spec: Path,
    hlfr_run: HLFRLedgers,
) -> None:
    experiment = load_hlfr_experiment(hlfr_spec)
    records = read_jsonl(hlfr_run.hlfr, HLFRExperimentRecord)

    with pytest.raises(ValueError, match="whole batches of 5"):
        hlfr_experiment_batches(experiment, records[:7])
    with pytest.raises(ValueError, match="another experiment spec"):
        hlfr_experiment_batches(experiment.model_copy(update={"seed": 7}), records)


def test_the_critic_must_share_the_editors_vocabulary(hlfr_spec: Path) -> None:
    experiment = load_hlfr_experiment(hlfr_spec)
    editor = load_backbone(experiment.editor, torch.device("cpu"))
    critic = load_backbone(experiment.critic, torch.device("cpu"))
    require_shared_vocabulary(editor, critic)
    critic.tokenizer.add_tokens(["<extra>"])
    with pytest.raises(ValueError, match="different vocabularies"):
        require_shared_vocabulary(editor, critic)
