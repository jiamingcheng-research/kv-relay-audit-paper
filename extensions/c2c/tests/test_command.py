from __future__ import annotations

from pathlib import Path

import pytest
import tomli
import tomli_w
from kv_relay_audit.analysis.aggregate import read_aggregate
from kv_relay_audit.cli import main as audit
from kv_relay_audit.contracts.c2c import C2CProseBatch, C2CRegistryBatch, load_c2c_experiment
from kv_relay_audit.contracts.design import LocalDataset
from kv_relay_audit.jsonl import read_json_lines
from pydantic import TypeAdapter

from kv_relay_audit_c2c.cli import main
from tests.stand_ins import REPO

EXPERIMENTS = REPO / "experiments" / "c2c"
DOCUMENTS: TypeAdapter[C2CRegistryBatch | C2CProseBatch] = TypeAdapter(
    C2CRegistryBatch | C2CProseBatch
)


def _tiny_experiment(directory: Path, base: Path, *, receiver: Path, sender: Path) -> Path:
    with base.open("rb") as handle:
        spec = tomli.load(handle)
    spec["receiver"] |= {"model": str(receiver), "revision": "main"}
    spec["sender"] |= {"model": str(sender), "revision": "main"}
    dataset = base.parent / spec["task"]["dataset"]["file"]
    spec["task"]["dataset"]["file"] = str(dataset.resolve())
    spec["decoding"]["max_new_tokens"] = 3
    path = directory / base.name
    with path.open("wb") as handle:
        tomli_w.dump(spec, handle)
    return path


@pytest.mark.parametrize(
    ("experiment_name", "ledger_format"),
    [("c2c-receiver-necessity", "c2c-registry"), ("c2c-receiver-necessity-prose", "c2c-prose")],
)
def test_a_run_writes_the_batch_documents_the_aggregate_counts(
    tmp_path: Path,
    receiver_checkpoint: Path,
    sender_checkpoint: Path,
    baseline_root: Path,
    experiment_name: str,
    ledger_format: str,
) -> None:
    experiment_path = _tiny_experiment(
        tmp_path,
        EXPERIMENTS / f"{experiment_name}.toml",
        receiver=receiver_checkpoint,
        sender=sender_checkpoint,
    )
    out = tmp_path / "documents"
    arguments = ["run", str(experiment_path), "--seed", "43", "--baseline-root", str(baseline_root)]
    arguments += ["--out", str(out), "--device", "cpu", "--batch", "0"]

    main(arguments)

    path = out / "seed-43" / "batch-00.json"
    document = DOCUMENTS.validate_json(path.read_bytes())
    experiment = load_c2c_experiment(experiment_path)
    assert isinstance(experiment.task.dataset, LocalDataset)
    assert isinstance(document, C2CProseBatch) == (ledger_format == "c2c-prose")
    assert [run.arm for run in document.arms] == list(experiment.arm_order[43])
    records = read_json_lines(experiment_path.parent / experiment.task.dataset.file, limit=20)
    by_arm = {run.arm: run.examples for run in document.arms}
    assert [example.example_id for example in by_arm["zero"]] == [
        record["example_id"] for record in records
    ]
    assert [example.donor_example_id for example in by_arm["constrained_deranged_private"]] == [
        record["metadata"]["donor_example_id"] for record in records
    ]
    assert {example.fused_prefix_length for example in by_arm["zero"]} == {0}
    assert {example.sender_tokens for example in by_arm["zero"]} == {None}
    assert all(example.fused_prefix_length > 0 for example in by_arm["true_private"])
    assert all(
        len(example.generated_token_ids) <= 3 for run in document.arms for example in run.examples
    )
    assert [example.sampling_seed for example in by_arm["zero"]] == [
        example.sampling_seed for example in by_arm["true_private"]
    ]

    aggregate = tmp_path / "aggregate.json"
    audit(
        [
            "aggregate",
            experiment_name,
            "--format",
            ledger_format,
            "--out",
            str(aggregate),
            str(path),
        ]
    )

    counted = read_aggregate(aggregate)
    assert sorted(run.arm for run in counted.runs) == sorted(experiment.arms)
    for arm in experiment.arms:
        run = counted.run(43, arm)
        assert run.examples == 20
        assert run.parse_passed == sum(example.parse_passed for example in by_arm[arm])

    with pytest.raises(FileExistsError):
        main(arguments)


@pytest.mark.parametrize(
    ("batches", "message"),
    [
        (["-1"], r"batches 0 to 24, not \[-1\]"),
        (["25"], r"batches 0 to 24, not \[25\]"),
        (["3", "3"], "more than once"),
    ],
)
def test_a_batch_selection_the_experiment_cannot_run_is_rejected_before_any_model_loads(
    tmp_path: Path, baseline_root: Path, batches: list[str], message: str
) -> None:
    arguments = ["run", str(EXPERIMENTS / "c2c-receiver-necessity.toml"), "--seed", "42"]
    arguments += ["--baseline-root", str(baseline_root), "--out", str(tmp_path), "--device", "cpu"]

    with pytest.raises(ValueError, match=message):
        main([*arguments, *(word for batch in batches for word in ("--batch", batch))])

    assert list(tmp_path.iterdir()) == []
