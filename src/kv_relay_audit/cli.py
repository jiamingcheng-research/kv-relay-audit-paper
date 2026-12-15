"""The ``kv-relay-audit`` command line."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from kv_relay_audit import cli_options
from kv_relay_audit.analysis.aggregate import aggregate, write_aggregate
from kv_relay_audit.analysis.collisions import GoldCollisions, gold_collisions, write_collisions
from kv_relay_audit.analysis.outcomes import READERS, read_outcomes
from kv_relay_audit.contracts.donors import DONOR_POLICIES
from kv_relay_audit.contracts.experiment import RelayExperimentSpec, load_experiment
from kv_relay_audit.contracts.hlfr import load_hlfr_experiment
from kv_relay_audit.report import ANALYSIS_FILE, FIGURES_DIR, TABLES_DIR
from kv_relay_audit.report.analyze import analyze, read_analysis, write_analysis
from kv_relay_audit.report.tables import write_tables
from kv_relay_audit.tasks.base import Task
from kv_relay_audit.tasks.registry import task_for_experiment


def _prepare(
    experiment: RelayExperimentSpec, path: Path
) -> tuple[Task[Any], tuple[Sequence[Any], ...]]:
    from kv_relay_audit.tasks.records import experiment_batches

    task = task_for_experiment(experiment)
    return task, experiment_batches(experiment, task, experiment_dir=path.parent)


def _run(args: argparse.Namespace) -> None:
    # torch and transformers load only for this command.
    from kv_relay_audit.relay.command import run_arm

    experiment = load_experiment(args.experiment)
    arm = experiment.arm(args.arm)
    seed = experiment.receiver_seed(args.seed)
    task, batches = _prepare(experiment, args.experiment)
    run_arm(
        task=task,
        experiment=experiment,
        arm=arm,
        seed=seed,
        batches=batches[: args.max_batches],
        device_name=args.device,
        ledger=args.ledger,
    )


def _hlfr(args: argparse.Namespace) -> None:
    # Like run, the bolt-on commands load torch and transformers only when they run.
    from kv_relay_audit.hlfr.command import hlfr_batches, run_hlfr

    experiment = load_hlfr_experiment(args.experiment)
    run_hlfr(
        experiment=experiment,
        batches=hlfr_batches(experiment, args.experiment)[: args.max_batches],
        device_name=args.device,
        critic_device_name=args.critic_device,
        ledger=args.ledger,
    )


def _hlfr_random_token(args: argparse.Namespace) -> None:
    from kv_relay_audit.hlfr.command import run_random_token_follow_up

    run_random_token_follow_up(
        experiment=load_hlfr_experiment(args.experiment),
        hlfr_ledger=args.hlfr_ledger,
        device_name=args.device,
        ledger=args.ledger,
    )


def _aggregate(args: argparse.Namespace) -> None:
    outcomes = read_outcomes(args.format, args.ledgers)
    write_aggregate(aggregate(args.name, args.format, args.ledgers, outcomes), args.out)


def _collisions(args: argparse.Namespace) -> None:

    experiments = []
    for experiment_path in args.experiments:
        experiment = load_experiment(experiment_path)
        if experiment.regime != "natural":
            raise ValueError(f"{experiment.name} is not a natural-regime experiment")
        _, batches = _prepare(experiment, experiment_path)
        experiments.append(
            gold_collisions(
                experiment.name,
                batches,
                DONOR_POLICIES[experiment.donor_policy],
            )
        )
    write_collisions(GoldCollisions(experiments=tuple(experiments)), args.out)


def _analyze(args: argparse.Namespace) -> None:
    write_analysis(analyze(args.results), args.results / ANALYSIS_FILE)


def _tables(args: argparse.Namespace) -> None:
    write_tables(read_analysis(args.results / ANALYSIS_FILE), args.results / TABLES_DIR)


def _figures(args: argparse.Namespace) -> None:
    # matplotlib comes with the optional figures extra, so only this command imports it.
    from kv_relay_audit.report.figures import write_figures

    write_figures(read_analysis(args.results / ANALYSIS_FILE), args.results / FIGURES_DIR)


def _run_options(run: argparse.ArgumentParser) -> None:
    cli_options.add_experiment(run)
    cli_options.add_arm(run)
    cli_options.add_seed(run)
    cli_options.add_ledger(run)
    cli_options.add_device(run, default="cuda")
    cli_options.add_max_batches(run)


def _hlfr_options(hlfr: argparse.ArgumentParser) -> None:
    cli_options.add_experiment(hlfr)
    cli_options.add_ledger(hlfr)
    cli_options.add_device(hlfr, default="cuda:0", help="the editor's device")
    hlfr.add_argument("--critic-device", default="cuda:1", help="the critic's device")
    cli_options.add_max_batches(hlfr)


def _hlfr_random_token_options(random_token: argparse.ArgumentParser) -> None:
    cli_options.add_experiment(random_token)
    random_token.add_argument(
        "--hlfr-ledger", type=Path, required=True, help="the ledger the hlfr command wrote"
    )
    cli_options.add_ledger(random_token)
    cli_options.add_device(random_token, default="cuda:0", help="the editor's device")


def _aggregate_options(summarize: argparse.ArgumentParser) -> None:
    summarize.add_argument("name", help="the aggregate's name, use the spec name when available")
    summarize.add_argument(
        "--format", required=True, choices=tuple(READERS), help="input ledger format"
    )
    summarize.add_argument("--out", type=Path, required=True, help="aggregate JSON to write")
    summarize.add_argument("ledgers", type=Path, nargs="+", help="every ledger of the experiment")


def _collisions_options(collisions: argparse.ArgumentParser) -> None:
    collisions.add_argument(
        "experiments", type=Path, nargs="+", help="natural-regime experiment specs"
    )
    collisions.add_argument("--out", type=Path, required=True, help="JSON to write")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kv-relay-audit")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(
        name: str, help: str, handler: Callable[[argparse.Namespace], None]
    ) -> argparse.ArgumentParser:
        subparser = commands.add_parser(name, help=help)
        subparser.set_defaults(handler=handler)
        return subparser

    def report(
        name: str, help: str, handler: Callable[[argparse.Namespace], None], results_help: str
    ) -> None:
        command(name, help, handler).add_argument(
            "--results", type=Path, default=Path("results"), help=results_help
        )

    _run_options(command("run", "run one arm of an experiment for one receiver seed", _run))
    _hlfr_options(
        command(
            "hlfr",
            "run the bolt-on experiment: drafts, critic, and the editor under each condition",
            _hlfr,
        )
    )
    _hlfr_random_token_options(
        command(
            "hlfr-random-token",
            "edit a bolt-on run's drafts with random-token slots (the follow-up control)",
            _hlfr_random_token,
        )
    )
    _aggregate_options(
        command(
            "aggregate",
            "count one experiment's ledgers into the aggregate the analysis reads",
            _aggregate,
        )
    )
    _collisions_options(
        command("collisions", "count examples whose donor shares their gold answer", _collisions)
    )
    report(
        "analyze",
        "compute the statistics from a results directory's aggregates",
        _analyze,
        f"writes {ANALYSIS_FILE.as_posix()} here",
    )
    report(
        "tables",
        "render the tables from a results directory's analysis.json",
        _tables,
        f"writes {TABLES_DIR.as_posix()}/*.tex here",
    )
    report(
        "figures",
        "render the data figures from analysis.json (needs the figures extra)",
        _figures,
        f"writes {FIGURES_DIR.as_posix()}/*.pdf here",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)
