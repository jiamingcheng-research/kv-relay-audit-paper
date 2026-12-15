"""Synthetic judger and editor outputs, one per path of the answer parsers, with the
score each path gives."""

from __future__ import annotations

from typing import Any

from kv_relay_audit.jsonl import read_json_lines
from tests.support.paths import FIXTURES


def judger_outputs(name: str) -> list[dict[str, Any]]:
    return read_json_lines(FIXTURES / f"{name}-outputs.jsonl")


def fixture_id(fixture: dict[str, Any]) -> str:
    return f"{fixture['model']}-{fixture['example_id']}"
