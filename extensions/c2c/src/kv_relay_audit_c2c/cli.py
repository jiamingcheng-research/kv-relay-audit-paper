"""The ``kv-relay-audit-c2c`` command line."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from kv_relay_audit import cli_options
from kv_relay_audit.contracts.c2c import load_c2c_experiment
from kv_relay_audit.tasks.receiver_necessity import ReceiverNecessityTask
from kv_relay_audit.tasks.records import experiment_batches


def _selected(count: int, requested: Sequence[int] | None) -> tuple[int, ...]:
    if requested is None:
        return tuple(range(count))
    outside = [index for index in requested if not 0 <= index < count]
    if outside:
        raise ValueError(f"the experiment has batches 0 to {count - 1}, not {outside}")
    if len(set(requested)) != len(requested):
        raise ValueError(f"batches {list(requested)} name a batch more than once")
    return tuple(requested)


def _run(args: argparse.Namespace) -> None:
    experiment = load_c2c_experiment(args.experiment)
    seed = experiment.receiver_seed(args.seed)
    task = ReceiverNecessityTask(
        system_message=experiment.system_message, parser_contract=experiment.parser_contract
    )
    batches = experiment_batches(experiment, task, experiment_dir=args.experiment.parent)
    # torch and transformers load only once the run is resolved.
    from kv_relay_audit_c2c.command import run

    run(
        experiment,
        seed=seed,
        task=task,
        batches={index: batches[index] for index in _selected(len(batches), args.batch)},
        baseline_root=args.baseline_root,
        out=args.out,
        device_name=args.device,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kv-relay-audit-c2c")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run every arm of a C2C experiment for one receiver seed")
    cli_options.add_experiment(run)
    cli_options.add_seed(run)
    cli_options.add_baseline_root(
        run, help="directory holding the experiment's C2C checkout and projector checkpoint"
    )
    run.add_argument(
        "--out", type=Path, required=True, help="writes seed-<seed>/batch-<index>.json here"
    )
    run.add_argument(
        "--batch",
        type=int,
        action="append",
        help="run only this batch index; repeat for several (default: every batch)",
    )
    cli_options.add_device(run, default="cuda:0")
    run.set_defaults(handler=_run)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)
