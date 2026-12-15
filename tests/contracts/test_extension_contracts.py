from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from kv_relay_audit.analysis.outcomes import read_outcomes
from kv_relay_audit.contracts.c2c import (
    C2CArmRun,
    C2CBatchIdentity,
    C2CExample,
    C2CExperimentSpec,
    C2CProseBatch,
    C2CRegistryBatch,
    C2CRunConfig,
    load_c2c_experiment,
)
from kv_relay_audit.contracts.kvcomm import (
    KVCommExperimentSpec,
    KVCommIdentity,
    KVCommOutcome,
    KVCommReceiver,
    KVCommRecord,
    KVCommRunConfig,
    load_kvcomm_experiment,
)
from kv_relay_audit.contracts.runtime import RuntimeEnvironment
from tests.support.paths import C2C_PROSE, C2C_REGISTRY, KVCOMM_EXPERIMENT

RUNTIME = RuntimeEnvironment(
    python="3.10.12",
    torch="2.9.0",
    cuda_runtime=None,
    transformers="4.52.4",
    device="cpu",
    gpu_driver=None,
)


def _c2c_spec(**changes: object) -> dict:
    spec = load_c2c_experiment(C2C_REGISTRY).model_dump()
    return spec | changes


def test_a_c2c_experiment_runs_every_arm_once_per_seed() -> None:
    order = _c2c_spec()["arm_order"]
    with pytest.raises(ValidationError, match="not an order of the experiment's arms"):
        C2CExperimentSpec.model_validate(_c2c_spec(arm_order=order | {42: order[42][:-1]}))
    with pytest.raises(ValidationError, match="names seeds"):
        C2CExperimentSpec.model_validate(_c2c_spec(seeds=(42, 43)))


def test_baseline_experiments_reject_unknown_arms() -> None:
    added = "no_such_arm"
    spec = _c2c_spec()
    arms = (*spec["arms"], added)
    order = {seed: (*names, added) for seed, names in spec["arm_order"].items()}
    with pytest.raises(ValidationError, match="unknown"):
        C2CExperimentSpec.model_validate(spec | {"arms": arms, "arm_order": order})
    kvcomm = load_kvcomm_experiment(KVCOMM_EXPERIMENT).model_dump()
    with pytest.raises(ValidationError, match="unknown"):
        KVCommExperimentSpec.model_validate(kvcomm | {"arms": (*kvcomm["arms"], added)})


def test_a_c2c_experiment_decodes_by_per_instance_sampling() -> None:
    with pytest.raises(ValidationError, match="sampling"):
        C2CExperimentSpec.model_validate(_c2c_spec(decoding={"max_new_tokens": 8}))


def _c2c_example(example_id: str, batch_index: int, *, label: str | None) -> C2CExample:
    return C2CExample(
        example_id=example_id,
        batch_index=batch_index,
        gold="A",
        output_text=f"FINAL: {label}" if label else "",
        generated_token_ids=(1, 2),
        ended_with_eos=True,
        cap_hit=False,
        parsed_label=label,
        parse_passed=label is not None,
        parse_reason=None if label else "missing_final_field",
        correct=label == "A",
        sampling_seed=7,
        donor_example_id=None,
        sender_tokens=None,
        receiver_carrier_tokens=11,
        terminal_tokens=5,
        fused_prefix_length=0,
    )


def _c2c_arms(prefix: str) -> tuple[C2CArmRun, ...]:
    return tuple(
        C2CArmRun(
            arm=arm,
            examples=(
                _c2c_example(f"{prefix}-03-00", 3, label="A"),
                _c2c_example(f"{prefix}-03-01", 3, label=None),
            ),
        )
        for arm in ("zero", "true_private")
    )


def test_the_c2c_documents_a_run_writes_are_the_ones_the_c2c_readers_take(
    tmp_path: Path,
) -> None:
    registry_experiment = load_c2c_experiment(C2C_REGISTRY)
    prose_experiment = load_c2c_experiment(C2C_PROSE)
    registry = C2CRegistryBatch(
        identity=C2CBatchIdentity(
            receiver_seed=43,
            test_data_accessed=False,
            config=C2CRunConfig(experiment=registry_experiment, runtime=RUNTIME),
        ),
        batch_index=3,
        arms=_c2c_arms("receiver-necessity"),
    )
    prose = C2CProseBatch(
        receiver_seed=43,
        test_data_accessed=False,
        batch_index=3,
        config=C2CRunConfig(experiment=prose_experiment, runtime=RUNTIME),
        arms=_c2c_arms("receiver-necessity-prose-v1"),
    )
    for name, document, ledger_format in (
        ("registry.json", registry, "c2c-registry"),
        ("prose.json", prose, "c2c-prose"),
    ):
        path = tmp_path / name
        path.write_text(document.model_dump_json(), encoding="utf-8")

        outcomes = read_outcomes(ledger_format, [path])

        assert [(outcome.arm, outcome.correct, outcome.prediction) for outcome in outcomes] == [
            ("zero", True, "A"),
            ("zero", False, None),
            ("true_private", True, "A"),
            ("true_private", False, None),
        ]
        assert {(outcome.seed, outcome.batch_index) for outcome in outcomes} == {(43, 3)}


def test_a_kvcomm_record_is_the_line_the_kvcomm_reader_takes(tmp_path: Path) -> None:
    experiment = load_kvcomm_experiment(KVCOMM_EXPERIMENT)
    record = KVCommRecord(
        identity=KVCommIdentity(
            benchmark="receiver_necessity",
            model=experiment.model.model,
            split=experiment.task.split,
            seed=44,
            example_id="receiver-necessity-07-02",
            config=KVCommRunConfig(experiment=experiment, arm="zero", runtime=RUNTIME),
        ),
        receiver=KVCommReceiver(
            arm="zero",
            cache_source="true_private",
            source_example_id="receiver-necessity-07-02",
            sampling_seed=9,
            batch_index=7,
            sender_prompt_tokens=60,
            receiver_prompt_tokens=90,
            communicated_lengths=(60, 1),
        ),
        outcome=KVCommOutcome(
            raw_output="FINAL: C",
            generated_token_ids=(3, 4),
            parsed_label="C",
            parse_passed=True,
            parse_reason=None,
            correct=False,
            generation_cap_hit=False,
            eos_reached=True,
        ),
        test_data_accessed=False,
    )
    path = tmp_path / "seed44-zero.jsonl"
    path.write_text(record.model_dump_json() + "\n", encoding="utf-8")

    (outcome,) = read_outcomes("kvcomm", [path])

    assert (outcome.model, outcome.seed, outcome.arm, outcome.batch_index) == (
        "Qwen/Qwen3-8B",
        44,
        "zero",
        7,
    )
    assert (outcome.correct, outcome.parse_passed, outcome.prediction) == (False, True, "C")
