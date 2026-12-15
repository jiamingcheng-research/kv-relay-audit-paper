from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import tomli
import tomli_w
from kv_relay_audit.analysis.aggregate import read_aggregate
from kv_relay_audit.cli import main as audit
from kv_relay_audit.contracts.kvcomm import KVCommRecord, load_kvcomm_experiment
from kv_relay_audit.jsonl import read_json_lines, read_jsonl

from kv_relay_audit_kvcomm.cli import main
from kv_relay_audit_kvcomm.upstream import communicator_module
from tests.stand_ins import LAYERS, REPO

EXPERIMENT = REPO / "experiments" / "kvcomm" / "kvcomm-qwen3-8b.toml"
DATASET = REPO / "data" / "receiver-necessity-qwen3.jsonl"
ARMS = ("zero", "constrained_deranged_private", "direct_text_reference")


def _tiny_experiment(directory: Path, checkpoint: Path) -> Path:
    with EXPERIMENT.open("rb") as handle:
        spec = tomli.load(handle)
    spec["model"] |= {"model": str(checkpoint), "revision": "main"}
    spec["task"]["dataset"]["file"] = str(DATASET)
    spec["communicator"] |= {"layer_to": LAYERS - 1, "layers": [2]}
    spec["decoding"]["max_new_tokens"] = 3
    path = directory / "kvcomm.toml"
    with path.open("wb") as handle:
        tomli_w.dump(spec, handle)
    return path


def test_each_arm_appends_one_record_per_example_that_the_aggregate_counts(
    tmp_path: Path, checkpoint: Path, baseline_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    experiment = _tiny_experiment(tmp_path, checkpoint)
    checkout = load_kvcomm_experiment(experiment).kvcomm.path(baseline_root)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(communicator_module(checkout), "CALLS", calls)
    ledger = tmp_path / "kvcomm.jsonl"
    for arm in ARMS:
        main(
            [
                "run",
                str(experiment),
                "--arm",
                arm,
                "--seed",
                "44",
                "--baseline-root",
                str(baseline_root),
                "--ledger",
                str(ledger),
                "--device",
                "cpu",
                "--max-batches",
                "1",
            ]
        )

    records = read_jsonl(ledger, KVCommRecord)
    by_arm = {arm: [record for record in records if record.receiver.arm == arm] for arm in ARMS}
    dataset = read_json_lines(DATASET, limit=20)
    assert {len(rows) for rows in by_arm.values()} == {20}
    assert [record.receiver.source_example_id for record in by_arm["zero"]] == [
        row["example_id"] for row in dataset
    ]
    assert [
        record.receiver.source_example_id for record in by_arm["constrained_deranged_private"]
    ] == [row["metadata"]["donor_example_id"] for row in dataset]
    for record in records:
        sender = record.receiver.sender_prompt_tokens
        assert record.receiver.communicated_lengths == (sender, 1, sender, 1)
        assert len(record.outcome.generated_token_ids) <= 3
    assert {record.receiver.cache_source for record in by_arm["direct_text_reference"]} == {
        "intact_no_private"
    }
    assert [record.receiver.sampling_seed for record in by_arm["zero"]] == [
        record.receiver.sampling_seed for record in by_arm["direct_text_reference"]
    ]

    constructions = [call for call in calls if "layers_list" in call]
    generated = [call for call in calls if "max_new_tokens" in call]
    assert constructions == [
        {
            "layer_from": 0,
            "layer_to": LAYERS - 1,
            "top_layers": 0.3,
            "layers_list": [2],
            "apply_attn_tracer": False,
            "shift_back": False,
        }
    ] * len(ARMS)
    assert [call["communicated_nonzero"] for call in generated] == [False] * 20 + [True] * 40
    assert {(call["temperature"], call["top_p"], call["max_new_tokens"]) for call in generated} == {
        (0.6, 0.95, 3)
    }
    assert set(generated[0]["kwargs"]) == {
        "attention_mask",
        "do_sample",
        "pad_token_id",
        "return_dict_in_generate",
        "temperature",
        "top_p",
    }

    aggregate = tmp_path / "aggregate.json"
    audit(
        ["aggregate", "kvcomm-qwen3-8b", "--format", "kvcomm", "--out", str(aggregate), str(ledger)]
    )

    counted = read_aggregate(aggregate)
    assert sorted(run.arm for run in counted.runs) == sorted(ARMS)
    assert {counted.run(44, arm).examples for arm in ARMS} == {20}
