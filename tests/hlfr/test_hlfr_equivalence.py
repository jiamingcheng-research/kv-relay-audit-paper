"""The bolt-on runner against the archived runner it ports: every generation of a batch
and of the random-token follow-up, on random-weight checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from kv_relay_audit.backbone.loading import load_backbone
from kv_relay_audit.contracts.hlfr import (
    CONDITIONS,
    HLFRExperimentRecord,
    HLFRExperimentSpec,
    HLFRRunConfig,
    HLFRTaskName,
    RandomTokenRecord,
    load_hlfr_experiment,
)
from kv_relay_audit.hlfr.items import hlfr_items
from kv_relay_audit.hlfr.runner import run_hlfr_experiment, run_random_token
from kv_relay_audit.runtime import runtime_environment
from kv_relay_audit.tasks.records import dataset_records
from tests.oracles import paper_run_hlfr as paper
from tests.support.experiments import write_hlfr_experiment

TASKS = get_args(HLFRTaskName)
CPU = torch.device("cpu")


def _paper_wrapper(path: Path) -> paper.Wrapper:
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = Qwen3ForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    return paper.Wrapper(model=model.eval(), tokenizer=tokenizer)


def _caps(experiment: HLFRExperimentSpec) -> paper.Caps:
    return paper.Caps(
        draft=experiment.decoding.draft_max_new_tokens,
        critic=experiment.decoding.critic_max_new_tokens,
        editor=experiment.decoding.editor_max_new_tokens,
        slots=experiment.slots.count,
        alternatives=experiment.slots.alternatives,
    )


def _ids_and_texts(batch: paper.GenerationBatch) -> list[tuple[tuple[int, ...], str]]:
    return list(zip(batch.token_ids, batch.texts, strict=True))


def _hlfr_records(
    experiment_path: Path, *, batches: int
) -> tuple[HLFRExperimentSpec, HLFRRunConfig, list[HLFRExperimentRecord]]:
    experiment = load_hlfr_experiment(experiment_path)
    config = HLFRRunConfig(
        experiment=experiment,
        runtime=runtime_environment(CPU),
        critic_runtime=runtime_environment(CPU),
    )
    task = experiment.task
    items = hlfr_items(
        task, dataset_records(task.dataset, task.split, experiment_dir=experiment_path.parent)
    )
    records: list[HLFRExperimentRecord] = []
    run_hlfr_experiment(
        config=config,
        editor=load_backbone(experiment.editor, CPU),
        critic=load_backbone(experiment.critic, CPU),
        batches=experiment.batched(items)[:batches],
        write=records.append,
    )
    return experiment, config, records


@pytest.mark.parametrize("task", TASKS)
def test_a_batch_generates_what_the_papers_runner_generates(
    tmp_path: Path, tiny_qwen3: Path, tiny_qwen3_critic: Path, task: HLFRTaskName
) -> None:
    experiment_path = write_hlfr_experiment(
        tmp_path, editor=tiny_qwen3, critic=tiny_qwen3_critic, task=task, examples=5
    )
    experiment, _, records = _hlfr_records(experiment_path, batches=1)

    expected = paper.run_batch(
        task=task,
        questions=[record.question for record in records],
        example_ids=tuple(record.identity.example_id for record in records),
        receiver=_paper_wrapper(tiny_qwen3),
        critic=_paper_wrapper(tiny_qwen3_critic),
        caps=_caps(experiment),
    )

    def ours(generation_of) -> list[tuple[tuple[int, ...], str]]:
        return [
            (generation.token_ids, generation.text) for generation in map(generation_of, records)
        ]

    assert ours(lambda record: record.draft.generation) == _ids_and_texts(expected["draft"])
    assert ours(lambda record: record.critic) == _ids_and_texts(expected["critic"])
    for condition in CONDITIONS:
        assert ours(
            lambda record, condition=condition: record.conditions[condition].generation
        ) == _ids_and_texts(expected[condition]), condition
    hidden = [record.conditions["hidden"].generation.token_ids for record in records]
    assert hidden != [record.conditions["null"].generation.token_ids for record in records]


def test_the_random_token_follow_up_generates_what_the_papers_runner_generates(
    tmp_path: Path, tiny_qwen3: Path, tiny_qwen3_critic: Path
) -> None:
    experiment_path = write_hlfr_experiment(tmp_path, editor=tiny_qwen3, critic=tiny_qwen3_critic)
    experiment, config, records = _hlfr_records(experiment_path, batches=2)
    batches = (tuple(records[:5]), tuple(records[5:]))
    written: list[RandomTokenRecord] = []
    run_random_token(
        config=config,
        editor=load_backbone(experiment.editor, CPU),
        batches=batches,
        write=written.append,
    )

    wrapper = _paper_wrapper(tiny_qwen3)
    generator = torch.Generator(device="cpu").manual_seed(experiment.seed)
    expected = []
    for batch in batches:
        token_ids, generations = paper.run_random_token_batch(
            task=experiment.task.name,
            questions=[record.question for record in batch],
            drafts=[record.draft.generation.text for record in batch],
            receiver=wrapper,
            caps=_caps(experiment),
            generator=generator,
        )
        expected.extend(
            zip(map(tuple, token_ids.tolist()), _ids_and_texts(generations), strict=True)
        )
    assert [
        (
            record.prefix_token_ids,
            (record.outcome.generation.token_ids, record.outcome.generation.text),
        )
        for record in written
    ] == expected
