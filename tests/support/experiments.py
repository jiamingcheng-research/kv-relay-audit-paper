"""Local experiment specs and synthetic benchmark records."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import tomli
import tomli_w

from kv_relay_audit.contracts.design import TaskName
from kv_relay_audit.contracts.experiment import BackboneFamily, load_experiment
from kv_relay_audit.jsonl import read_json_lines
from kv_relay_audit.tasks.base import ItemT, Task
from tests.support.paths import DATASET, EXPERIMENTS, HLFR_EXPERIMENTS, PRIMARY_EXPERIMENT


def dataset_items(
    task: Task[ItemT], dataset: Path = DATASET, *, split: str = "calibration"
) -> tuple[ItemT, ...]:
    return task.items(read_json_lines(dataset), split=split)


def write_experiment(
    directory: Path,
    *,
    model: Path,
    base: Path = PRIMARY_EXPERIMENT,
    dataset: Path | None = None,
    family: str = "qwen3",
    latent_steps: int = 3,
    max_new_tokens: int = 5,
    greedy: bool = True,
    per_instance: bool = False,
    batch_size: int = 20,
    interface: str | None = None,
) -> Path:
    """``base`` on the checkpoint at ``model``, reading ``dataset`` if given, else
    ``base``'s own dataset file."""
    with base.open("rb") as handle:
        spec = tomli.load(handle)
    spec["backbone"] |= {"model": str(model), "revision": "main", "family": family}
    if dataset is None:
        dataset = base.parent / spec["task"]["dataset"]["file"]
    spec["task"]["dataset"] = {"file": str(dataset.resolve())}
    examples = spec["geometry"]["batches"] * spec["geometry"]["batch_size"]
    spec["geometry"] |= {
        "latent_steps": latent_steps,
        "batch_size": batch_size,
        "batches": examples // batch_size,
    }
    if interface is not None:
        spec["geometry"]["interface"] = interface
    sampling = {**spec["decoding"]["sampling"], "per_instance": per_instance}
    spec["decoding"] = {"max_new_tokens": max_new_tokens} | (
        {} if greedy else {"sampling": sampling}
    )
    path = directory / "experiment.toml"
    with path.open("wb") as handle:
        tomli_w.dump(spec, handle)
    return path


HLFR_DATASETS = {
    "gsm8k": [
        {
            "question": f"  A crate holds {count} apples. How many apples do 2 crates hold?  ",
            "answer": f"Two crates hold 2 * {count} = {2 * count} apples.\n#### {2 * count:,}",
        }
        for count in range(495, 509)
    ],
    "arc_challenge": [
        {
            "id": f"Mercury_{index}",
            "question": f"Which tool measures mass? ({index})",
            "choices": {
                "text": ["ruler", "balance", "thermometer", "compass"],
                "label": ["1", "2", "3", "4"] if index % 2 else ["A", "B", "C", "D"],
            },
            "answerKey": "2" if index % 2 else "B",
        }
        for index in range(14)
    ],
}
"""Dataset-shaped records: GSM8K golds with thousands separators, ARC with both label styles."""


def write_hlfr_experiment(
    directory: Path,
    *,
    editor: Path,
    critic: Path,
    task: str = "gsm8k",
    first: int = 2,
    examples: int = 10,
    max_new_tokens: int = 6,
) -> Path:
    """The bolt-on spec for ``task`` on local checkpoints, reading ``HLFR_DATASETS[task]``
    from dataset position ``first``."""
    name = "hlfr-gsm8k" if task == "gsm8k" else "hlfr-arc-challenge"
    with (HLFR_EXPERIMENTS / f"{name}.toml").open("rb") as handle:
        spec = tomli.load(handle)
    spec["editor"] |= {"model": str(editor), "revision": "main"}
    spec["critic"] |= {"model": str(critic), "revision": "main"}
    dataset = directory / f"{task}.jsonl"
    dataset.write_text("".join(json.dumps(record) + "\n" for record in HLFR_DATASETS[task]))
    spec["task"] |= {"first": first, "examples": examples, "dataset": {"file": str(dataset)}}
    spec["decoding"] = {
        "draft_max_new_tokens": max_new_tokens,
        "critic_max_new_tokens": max_new_tokens,
        "editor_max_new_tokens": max_new_tokens,
    }
    path = directory / f"{name}.toml"
    with path.open("wb") as handle:
        tomli_w.dump(spec, handle)
    return path


def synthetic_record(task: TaskName, index: int) -> dict[str, Any]:
    """A short record in the task's dataset format, so a tiny model reads it quickly."""
    label = "ABCD"[index % 4]
    if task == "gsm8k":
        return {"question": f"What is {index} plus one?", "answer": f"#### {index + 1}"}
    if task == "arc_challenge":
        return {
            "id": f"arc-{index}",
            "question": f"Question {index}?",
            "choices": {"text": ["w", "x", "y", "z"], "label": ["A", "B", "C", "D"]},
            "answerKey": label,
        }
    options = {"A": "w", "B": "x", "C": "y", "D": "z "}
    return {
        "id": f"source-{index}",
        "subject_name": "synthetic",
        "data": {
            "Question": f" Case {index}? ",
            "Options": options,
            "Correct Option": label,
            "Correct Answer": options[label].strip(),
        },
    }


def write_natural_experiment(
    tmp_path: Path,
    experiment_name: str,
    model: Path,
    family: BackboneFamily = "qwen3",
    *,
    indices: Iterable[int] = range(500),
) -> Path:
    base = EXPERIMENTS / f"{experiment_name}.toml"
    task = load_experiment(base).task.name
    dataset = tmp_path / "records.jsonl"
    dataset.write_text(
        "".join(json.dumps(synthetic_record(task, index)) + "\n" for index in indices),
        encoding="utf-8",
    )
    return write_experiment(tmp_path, model=model, base=base, dataset=dataset, family=family)
