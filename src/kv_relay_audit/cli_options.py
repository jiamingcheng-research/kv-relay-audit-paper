"""Arguments shared by the core and extension commands."""

from __future__ import annotations

import argparse
from pathlib import Path


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return number


def add_experiment(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("experiment", type=Path, help="experiment spec TOML file")


def add_seed(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, required=True, help="receiver seed")


def add_arm(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--arm", required=True, help="arm named in the experiment spec")


def add_ledger(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ledger", type=Path, required=True, help="JSONL ledger to append the records to"
    )


def add_device(
    parser: argparse.ArgumentParser, *, default: str, help: str = "model device"
) -> None:
    parser.add_argument("--device", default=default, help=help)


def add_max_batches(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-batches",
        type=positive_int,
        default=None,
        help="stop after the first N batches of the experiment",
    )


def add_baseline_root(parser: argparse.ArgumentParser, *, help: str) -> None:
    parser.add_argument("--baseline-root", type=Path, required=True, help=help)
