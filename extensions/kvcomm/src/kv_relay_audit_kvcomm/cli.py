"""The ``kv-relay-audit-kvcomm`` command line."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from kv_relay_audit import cli_options
from kv_relay_audit.contracts.kvcomm import load_kvcomm_experiment
from kv_relay_audit.tasks.receiver_necessity import ReceiverNecessityTask
from kv_relay_audit.tasks.records import experiment_batches


def _run(args: argparse.Namespace) -> None:
    experiment = load_kvcomm_experiment(args.experiment)
    arm = experiment.arm(args.arm)
    seed = experiment.receiver_seed(args.seed)
    # KVComm's user turns carry no system message.
    task = ReceiverNecessityTask(system_message="", parser_contract=experiment.parser_contract)
    batches = experiment_batches(experiment, task, experiment_dir=args.experiment.parent)[
        : args.max_batches
    ]
    # torch and transformers load only once the run is resolved.
    from kv_relay_audit_kvcomm.command import run

    run(
        experiment,
        arm=arm,
        seed=seed,
        task=task,
        batches=batches,
        baseline_root=args.baseline_root,
        ledger=args.ledger,
        device_name=args.device,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kv-relay-audit-kvcomm")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="run one arm of the KVComm experiment for one receiver seed"
    )
    cli_options.add_experiment(run)
    cli_options.add_arm(run)
    cli_options.add_seed(run)
    cli_options.add_baseline_root(run, help="directory holding the experiment's KVComm checkout")
    cli_options.add_ledger(run)
    cli_options.add_device(run, default="cuda:0")
    cli_options.add_max_batches(run)
    run.set_defaults(handler=_run)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)
