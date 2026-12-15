from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from kv_relay_audit.analysis.aggregate import read_aggregate
from kv_relay_audit.analysis.outcomes import LedgerFormat, read_outcomes
from kv_relay_audit.cli import main
from kv_relay_audit.contracts.c2c import (
    C2CArmRun,
    C2CBatchIdentity,
    C2CExample,
    C2CProseBatch,
    C2CRegistryBatch,
    C2CRunConfig,
    load_c2c_experiment,
)
from kv_relay_audit.contracts.hlfr import CONDITIONS, HLFRExperimentRecord
from kv_relay_audit.contracts.runtime import RuntimeEnvironment
from kv_relay_audit.jsonl import read_jsonl
from tests.support.commands import HLFRLedgers
from tests.support.paths import C2C_PROSE, C2C_REGISTRY

RUNTIME = RuntimeEnvironment(
    python="3.10.12",
    torch="2.9.0",
    cuda_runtime=None,
    transformers="4.52.4",
    device="cpu",
    gpu_driver=None,
)


def _arms(batch_index: int) -> tuple[C2CArmRun, ...]:
    example = C2CExample(
        example_id="receiver-necessity-02-01",
        batch_index=batch_index,
        gold="A",
        output_text="FINAL: A",
        generated_token_ids=(1, 2),
        ended_with_eos=True,
        cap_hit=False,
        parsed_label="A",
        parse_passed=True,
        parse_reason=None,
        correct=True,
        sampling_seed=7,
        donor_example_id=None,
        sender_tokens=None,
        receiver_carrier_tokens=11,
        terminal_tokens=5,
        fused_prefix_length=0,
    )
    return (C2CArmRun(arm="zero", examples=(example,)),)


def _registry(example_batch: int) -> C2CRegistryBatch:
    config = C2CRunConfig(experiment=load_c2c_experiment(C2C_REGISTRY), runtime=RUNTIME)
    identity = C2CBatchIdentity(receiver_seed=42, test_data_accessed=False, config=config)
    return C2CRegistryBatch(identity=identity, batch_index=2, arms=_arms(example_batch))


def _prose(example_batch: int) -> C2CProseBatch:
    return C2CProseBatch(
        receiver_seed=42,
        test_data_accessed=False,
        batch_index=2,
        config=C2CRunConfig(experiment=load_c2c_experiment(C2C_PROSE), runtime=RUNTIME),
        arms=_arms(example_batch),
    )


def _write(path: Path, document: BaseModel) -> Path:
    path.write_text(document.model_dump_json(), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("ledger_format", "document"), [("c2c-registry", _registry), ("c2c-prose", _prose)]
)
def test_a_c2c_reader_rejects_an_example_from_another_batch(
    tmp_path: Path, ledger_format: LedgerFormat, document: Callable[[int], BaseModel]
) -> None:
    path = _write(tmp_path / "batch-2.json", document(3))

    with pytest.raises(ValueError, match="not in this batch"):
        read_outcomes(ledger_format, [path])


def test_a_c2c_reader_rejects_a_document_without_its_run_config(tmp_path: Path) -> None:
    """The readers take only the documents today's runner writes."""
    document = _registry(2).model_dump(mode="json")
    del document["identity"]["config"]
    path = tmp_path / "batch-2.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValidationError, match="config"):
        read_outcomes("c2c-registry", [path])


def test_a_bolt_on_run_and_its_follow_up_count_into_one_aggregate(
    tmp_path: Path, hlfr_run: HLFRLedgers
) -> None:
    out = tmp_path / "hlfr-gsm8k.json"

    main(
        [
            "aggregate",
            "hlfr-gsm8k",
            "--format",
            "hlfr",
            "--out",
            str(out),
            str(hlfr_run.hlfr),
            str(hlfr_run.follow_up),
        ]
    )

    experiment = read_aggregate(out)
    arms = ["draft", "null", "visible", "hidden", "shuffled", "random_token"]
    assert [run.arm for run in experiment.runs] == arms
    assert {(run.examples, run.batch_examples) for run in experiment.runs} == {(10, (5, 5))}
    records = read_jsonl(hlfr_run.hlfr, HLFRExperimentRecord)
    for condition in CONDITIONS:
        assert experiment.run(42, condition).parse_passed == sum(
            record.conditions[condition].decision is not None for record in records
        )
        pair = experiment.pair(42, condition, "draft")
        assert pair.treatment_only == sum(
            record.conditions[condition].correct and not record.draft.correct for record in records
        )
    assert experiment.pair(42, "random_token", "draft").examples == 10
