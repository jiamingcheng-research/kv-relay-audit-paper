"""CPU runs used by the command and aggregate tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kv_relay_audit.cli import main


def run_native(experiment: Path, arm: str, ledger: Path, *, seed: int = 42) -> None:
    main(
        [
            "run",
            str(experiment),
            "--arm",
            arm,
            "--seed",
            str(seed),
            "--ledger",
            str(ledger),
            "--device",
            "cpu",
            "--max-batches",
            "1",
        ]
    )


@dataclass(frozen=True)
class HLFRLedgers:
    hlfr: Path
    follow_up: Path


def run_hlfr_commands(experiment: Path) -> HLFRLedgers:
    """Run the CPU experiment and its random-token follow-up."""
    directory = experiment.parent
    hlfr, follow_up = directory / "hlfr.jsonl", directory / "random-token.jsonl"
    main(
        [
            "hlfr",
            str(experiment),
            "--ledger",
            str(hlfr),
            "--device",
            "cpu",
            "--critic-device",
            "cpu",
        ]
    )
    main(
        [
            "hlfr-random-token",
            str(experiment),
            "--hlfr-ledger",
            str(hlfr),
            "--ledger",
            str(follow_up),
            "--device",
            "cpu",
        ]
    )
    return HLFRLedgers(hlfr, follow_up)
