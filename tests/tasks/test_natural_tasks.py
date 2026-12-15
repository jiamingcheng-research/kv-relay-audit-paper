"""The natural benchmarks on in-memory records: readers, prompts and scores."""

from __future__ import annotations

from typing import Any

import pytest

from kv_relay_audit.contracts.arms import PAPER_ARMS
from kv_relay_audit.contracts.experiment import ParserContract, load_experiment
from kv_relay_audit.tasks.benchmarks import ARC_CHALLENGE, BENCHMARKS, GSM8K, MEDQA
from kv_relay_audit.tasks.natural import Benchmark, NaturalItem, NaturalTask, NoMetadata
from kv_relay_audit.tasks.registry import task_for_experiment
from tests.support.judger_outputs import fixture_id, judger_outputs
from tests.support.paths import EXPERIMENTS

PARSER_CONTRACTS: dict[str, ParserContract] = {
    experiment.backbone.model: experiment.backbone.parser_contract
    for experiment in map(load_experiment, EXPERIMENTS.glob("*.toml"))
    if experiment.regime == "natural"
}


@pytest.mark.parametrize("fixture", judger_outputs("natural"), ids=fixture_id)
def test_each_parser_path_scores_as_expected(fixture: dict[str, Any]) -> None:
    task = NaturalTask(
        BENCHMARKS[fixture["task"]],
        system_message="",
        parser_contract=PARSER_CONTRACTS[fixture["model"]],
    )
    item = NaturalItem(
        example_id=fixture["example_id"], question="", gold=fixture["gold"], metadata=NoMetadata()
    )
    score = task.score(fixture["raw_prediction"], item, cap_hit=fixture["cap_hit"])
    assert (score.prediction, score.correct, score.parse_reason) == (
        fixture["prediction"],
        fixture["correct"],
        fixture["parse_reason"],
    )


@pytest.mark.parametrize(
    ("parser_contract", "prediction", "parse_reason"),
    [("qwen-thinking", None, "truncated_thinking"), ("final-line-last", "C", None)],
)
def test_medqa_scores_under_the_backbones_parser_contract(
    parser_contract: ParserContract, prediction: str | None, parse_reason: str | None
) -> None:
    experiment = load_experiment(EXPERIMENTS / "medqa-qwen3-8b.toml")
    backbone = experiment.backbone.model_copy(update={"parser_contract": parser_contract})
    task = task_for_experiment(experiment.model_copy(update={"backbone": backbone}))
    item = NaturalItem(example_id="medqa-test-0000", question="", gold="C", metadata=NoMetadata())
    score = task.score("<think>open\nFINAL: C", item, cap_hit=False)
    assert (score.prediction, score.correct, score.parse_reason) == (
        prediction,
        prediction == "C",
        parse_reason,
    )


def test_gsm8k_gold_is_the_number_after_the_marker() -> None:
    records = [
        {"question": " Two plus two? ", "answer": "2 + 2 = 4\n#### 4"},
        {"question": "Big?", "answer": "#### 1,000"},
    ]
    items = GSM8K.items(records, split="train")
    assert [item.example_id for item in items] == ["gsm8k-train-0", "gsm8k-train-1"]
    assert [item.question for item in items] == ["Two plus two?", "Big?"]
    assert [item.gold for item in items] == ["4", "1000"]


def test_a_gsm8k_record_without_a_gold_number_is_rejected() -> None:
    records = [
        {"question": "Two?", "answer": "#### 2"},
        {"question": "None?", "answer": "2 + 2 = 4"},
    ]
    with pytest.raises(ValueError, match="gsm8k-train-1 has no gold number after ####"):
        GSM8K.items(records, split="train")


def _arc_record(answer_key: str) -> dict[str, Any]:
    return {
        "id": "Mercury_1",
        "question": "Which is a gas? ",
        "choices": {"text": ["ice ", "steam", "rock"], "label": ["1", "2", "3"]},
        "answerKey": answer_key,
    }


def test_arc_options_are_lowercase_lines_and_numeric_labels_map_to_letters() -> None:
    (item,) = ARC_CHALLENGE.items([_arc_record("2")], split="train")
    assert item.question == "Which is a gas?\na: ice\nb: steam\nc: rock"
    assert item.gold == "b"
    assert item.metadata.model_dump() == {"id": "Mercury_1"}


def test_an_arc_record_without_an_answer_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="arc_challenge-train-0 has no answer key"):
        ARC_CHALLENGE.items([_arc_record(" ")], split="train")


def test_medqa_examples_are_read_only_for_an_experiment() -> None:
    with pytest.raises(ValueError, match="experiment_items"):
        MEDQA.items([], split="test")


@pytest.mark.parametrize("benchmark", BENCHMARKS.values(), ids=lambda benchmark: benchmark.name)
def test_the_judger_reads_the_same_prompt_with_or_without_a_relay(benchmark: Benchmark) -> None:
    task = NaturalTask(benchmark, system_message="system", parser_contract="qwen-thinking")
    item = NaturalItem(example_id="x", question="Q?", gold="a", metadata=NoMetadata())
    relayed, alone = (
        task.messages(item, role="judger", arm=PAPER_ARMS["natural"][name])
        for name in ("true", "no_relay")
    )
    assert relayed == alone
    assert relayed[0] == {"role": "system", "content": "system"}
    assert "Q?" in relayed[1]["content"]
    for role in ("planner", "critic", "refiner"):
        (_, user) = task.messages(item, role=role, arm=PAPER_ARMS["natural"]["true"])
        assert "Question: Q?\n" in user["content"]
