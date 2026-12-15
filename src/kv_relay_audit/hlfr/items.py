"""The bolt-on experiment's examples: a window of a dataset split."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from kv_relay_audit.contracts.hlfr import HLFRTask
from kv_relay_audit.hlfr.task_rules import TASK_RULES, HLFRItem
from kv_relay_audit.tasks.natural import natural_example_id


def hlfr_items(task: HLFRTask, records: Sequence[Mapping[str, Any]]) -> tuple[HLFRItem, ...]:
    """The ``task.examples`` examples from dataset position ``task.first`` of the split's
    ``records``."""
    last = task.first + task.examples
    if len(records) < last:
        raise ValueError(
            f"{task.name} needs records {task.first}..{last - 1}, the split has {len(records)}"
        )
    read_item = TASK_RULES[task.name].read_item
    return tuple(
        read_item(records[position], natural_example_id(task.name, task.split, position))
        for position in range(task.first, last)
    )
