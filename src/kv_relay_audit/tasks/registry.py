"""Task constructors by the name an experiment spec gives."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from kv_relay_audit.contracts.design import TaskName
from kv_relay_audit.contracts.experiment import BackboneSpec, RelayExperimentSpec
from kv_relay_audit.tasks.base import Task
from kv_relay_audit.tasks.benchmarks import BENCHMARKS
from kv_relay_audit.tasks.natural import Benchmark, NaturalTask
from kv_relay_audit.tasks.receiver_necessity import ReceiverNecessityTask


def _receiver_necessity_task(backbone: BackboneSpec) -> ReceiverNecessityTask:
    return ReceiverNecessityTask(
        system_message=backbone.system_message, parser_contract=backbone.parser_contract
    )


def _natural_task(benchmark: Benchmark, backbone: BackboneSpec) -> NaturalTask:
    return NaturalTask(
        benchmark, system_message=backbone.system_message, parser_contract=backbone.parser_contract
    )


TASKS: dict[TaskName, Callable[[BackboneSpec], Task[Any]]] = {
    "receiver_necessity": _receiver_necessity_task,
    **{name: partial(_natural_task, benchmark) for name, benchmark in BENCHMARKS.items()},
}


def task_for_experiment(experiment: RelayExperimentSpec) -> Task[Any]:
    return TASKS[experiment.task.name](experiment.backbone)
