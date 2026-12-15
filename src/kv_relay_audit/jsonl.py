"""JSON documents, dataset rows and append-only ledgers."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from kv_relay_audit.contracts.base import ModelT

if TYPE_CHECKING:
    from kv_relay_audit.contracts.ledger import LedgerRecord


@contextmanager
def open_ledger(path: Path) -> Generator[Callable[[BaseModel], None]]:
    """A writer that appends one record per line; an existing ledger is never truncated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", buffering=1, encoding="utf-8") as handle:

        def write(record: BaseModel) -> None:
            handle.write(record.model_dump_json() + "\n")

        yield write


def _lines(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as handle:
        yield from (line for line in handle if line.strip())


def read_json_lines(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Parse non-blank dataset lines, optionally stopping after the first ``limit`` records."""
    return [json.loads(line) for line in islice(_lines(path), limit)]


def read_jsonl(path: Path, model: type[ModelT]) -> tuple[ModelT, ...]:
    """Validate ledger records by serialized keys, not Python field names."""
    return tuple(model.model_validate_json(line, by_name=False) for line in _lines(path))


def read_ledger(path: Path) -> tuple[LedgerRecord, ...]:
    from kv_relay_audit.contracts.ledger import LedgerRecord

    return read_jsonl(path, LedgerRecord)


def write_json(model: BaseModel, path: Path) -> None:
    """``model`` as indented JSON, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_text(model), encoding="utf-8")


def write_new_json(model: BaseModel, path: Path) -> None:
    """``write_json``, refusing to replace an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(_json_text(model))


def _json_text(model: BaseModel) -> str:
    return model.model_dump_json(indent=1) + "\n"
