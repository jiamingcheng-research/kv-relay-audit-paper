"""The tables, rendered from the analysis document as LaTeX body rows. Each renderer
returns the rows between ``\\midrule`` and ``\\bottomrule``; wording cells that
carry numbers are filled from the analysis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from kv_relay_audit.analysis.statistics import Verdict
from kv_relay_audit.report.design import (
    DERANGED,
    DIRECT,
    INTACT,
    LLAMA_GENERATION_CAP,
    NATURAL_DERANGED,
    NATURAL_RANDOM,
    NATURAL_TRUE,
    NATURAL_ZERO,
    NO_RELAY,
    PRIMARY_ROW,
    REGISTRY_ARMS,
    TOST_MARGIN_PP,
    TRUE,
    ZERO,
    natural_series,
)
from kv_relay_audit.report.document import (
    Analysis,
    BySeed,
    CalibratedReadout,
    FormatRates,
    NaturalReadout,
    per_seed,
)

VERDICT_BRANCHES = {"equivalence": "eq.", "advantage": "adv.", "deficit": "def."}


def verdict_cell(verdict: Verdict) -> str:
    """``equivalence + advantage`` -> ``eq.\\ + adv.``; ``not established`` -> ``not est.``"""
    if verdict.inconclusive:
        return "not est."
    return "\\ + ".join(VERDICT_BRANCHES[branch] for branch in verdict.branches)


def signed(value: float, digits: int) -> str:
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def inline_math(text: str) -> str:
    return f"${text}$"


def interval(bounds: Sequence[float], digits: int = 2) -> str:
    lower, upper = bounds
    return inline_math(f"[{signed(lower, digits)}, {signed(upper, digits)}]")


def p_value(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".removeprefix("0")


def two_sided_p(value: float) -> str:
    """Four decimals below .01, ``1.00`` at the ceiling, three decimals otherwise."""
    if value < 0.01:
        return p_value(value)
    return "1.00" if round(value, 3) >= 1.0 else p_value(value, 3)


def rate(value: float) -> str:
    return f"{value:.0f}" if value in (0.0, 100.0) else f"{value:.1f}"


def row(*cells: str) -> str:
    return " & ".join(cells) + " \\\\"


def _counts(correct: BySeed[int]) -> str:
    return "/".join(str(count) for count in per_seed(correct))


def calibrated(analysis: Analysis, *, with_contrasts: bool) -> list[str]:
    lines = []
    for readout in analysis.calibrated.rows.values():
        cells = [readout.label, *(_counts(readout.correct[arm]) for arm in REGISTRY_ARMS)]
        if with_contrasts:
            cells += [
                inline_math(signed(contrast.mean, 1))
                for contrast in (
                    readout.true_minus_deranged,
                    readout.true_minus_intact,
                    readout.intact_minus_zero,
                )
            ]
        lines.append(row(*cells))
    return lines


def _natural_rows(analysis: Analysis) -> list[NaturalReadout]:
    return list(analysis.natural.experiments.values())


def natural(analysis: Analysis) -> list[str]:
    return [
        row(
            experiment.backbone,
            experiment.task,
            inline_math(signed(experiment.true_minus_deranged.mean, 2)),
            interval(experiment.true_minus_deranged.ci90),
            p_value(experiment.holm_tost_p),
            verdict_cell(experiment.verdict),
        )
        for experiment in _natural_rows(analysis)
    ]


def natural_full(analysis: Analysis) -> list[str]:
    return [
        row(
            experiment.backbone,
            experiment.task,
            f"{experiment.mean_accuracy_pct[NATURAL_TRUE]:.2f}",
            f"{experiment.mean_accuracy_pct[NATURAL_DERANGED]:.2f}",
            inline_math(signed(experiment.true_minus_deranged.mean, 2)),
            interval(experiment.true_minus_deranged.ci90),
            p_value(experiment.true_minus_deranged.tost_p),
            p_value(experiment.holm_tost_p),
            two_sided_p(experiment.true_minus_deranged.two_sided_p),
            verdict_cell(experiment.verdict),
        )
        for experiment in _natural_rows(analysis)
    ]


def bootstrap(analysis: Analysis) -> list[str]:
    return [
        row(
            experiment.backbone,
            experiment.task,
            inline_math(signed(experiment.true_minus_deranged.mean, 2)),
            interval(experiment.bootstrap_ci95),
        )
        for experiment in _natural_rows(analysis)
    ]


def _per_seed_pairs(analysis: Analysis, first: str, second: str) -> list[str]:
    lines = []
    for experiment in _natural_rows(analysis):
        accuracy = experiment.accuracy_pct
        pairs = [
            f"{accuracy[first][seed]:.1f}/{accuracy[second][seed]:.1f}"
            for seed in map(str, experiment.seeds)
        ]
        lines.append(row(experiment.backbone, experiment.task, *pairs))
    return lines


def seed_true_deranged(analysis: Analysis) -> list[str]:
    return _per_seed_pairs(analysis, NATURAL_TRUE, NATURAL_DERANGED)


def seed_zero_random(analysis: Analysis) -> list[str]:
    return _per_seed_pairs(analysis, NATURAL_ZERO, NATURAL_RANDOM)


def _format_rows(
    rates: dict[str, BySeed[FormatRates]], arms: Sequence[tuple[str, str]]
) -> list[str]:
    lines = []
    for label, arm in arms:
        seeds = per_seed(rates[arm])
        lines.append(
            row(
                label,
                *(str(seed.correct) for seed in seeds),
                *(rate(seed.parse_rate_pct) for seed in seeds),
                *(rate(_recorded(seed.cap_hit_rate_pct)) for seed in seeds),
            )
        )
    return lines


def _recorded(value: float | None) -> float:
    if value is None:
        raise ValueError("the table needs a recorded cap-hit rate")
    return value


def prose_native(analysis: Analysis) -> list[str]:
    arms = (
        ("True", TRUE),
        ("Direct-text", DIRECT),
        ("Intact", INTACT),
        ("Deranged", DERANGED),
        ("Zero", ZERO),
    )
    return _format_rows(analysis.prose.per_seed, arms)


def c2c_prose(analysis: Analysis) -> list[str]:
    arms = (
        ("True", TRUE),
        ("Deranged", DERANGED),
        ("Intact", INTACT),
        ("Zero", ZERO),
        ("Direct-text", DIRECT),
    )
    return _format_rows(analysis.c2c_prose.per_seed, arms)


def no_relay(analysis: Analysis) -> list[str]:
    arms = (NO_RELAY, NATURAL_TRUE, NATURAL_DERANGED, NATURAL_ZERO)
    return [
        row(
            experiment.backbone,
            experiment.task,
            " / ".join(f"{value:.1f}" for value in per_seed(experiment.accuracy_pct[NO_RELAY])),
            *(f"{experiment.mean_accuracy_pct[arm]:.2f}" for arm in arms),
        )
        for experiment in analysis.natural.run_alone.values()
    ]


def llama(analysis: Analysis) -> list[str]:
    readout = analysis.llama
    if readout.parse_passed is None or readout.cap_hits is None:
        raise ValueError("the Llama table needs recorded parse and cap outcomes")
    parse_rate = 100 * readout.parse_passed / readout.examples
    cap = f"{LLAMA_GENERATION_CAP:,}".replace(",", "{,}")
    return [
        row(
            "Delivered default (identity realignment)",
            f"Direct-text-reference arm: {readout.cap_hits}/{readout.examples} outputs ran to the"
            f" {cap}-token generation cap with a {parse_rate:.0f}\\% parse rate",
        )
    ]


def _per_seed_signed(values: Sequence[float]) -> str:
    """``+2.0/{+}0.6/{-}1.8``: later signs braced so they typeset as unary."""
    first, *rest = (signed(value, 1) for value in values)
    return inline_math("/".join([first, *("{" + text[0] + "}" + text[1:] for text in rest)]))


def _true_minus_deranged(experiment: NaturalReadout) -> str:
    contrast = experiment.true_minus_deranged
    return f"{inline_math(signed(contrast.mean, 2))} {interval(contrast.ci90)}"


def _claim_calibrated(analysis: Analysis, primary: CalibratedReadout) -> str:
    seed_means = [row.true_minus_deranged.mean for row in analysis.calibrated.rows.values()]
    return row(
        "Native relay, calibrated",
        f"True arm {inline_math(_counts(primary.correct[TRUE]))} at 8B;"
        f" mean true$-$deranged {inline_math(signed(primary.true_minus_deranged.mean, 1))}"
        f" points (all five checkpoints: {inline_math(signed(min(seed_means), 1))}"
        f" to {inline_math(signed(max(seed_means), 1))})",
    )


def _claim_qwen3(analysis: Analysis) -> str:
    qwen3 = analysis.natural.select(natural_series("qwen3"))
    equivalent = [experiment for experiment in qwen3 if experiment.verdict.equivalence]
    advantages = [
        experiment
        for experiment in qwen3
        if experiment.verdict == Verdict(equivalence=True, detection="advantage")
    ]
    largest_endpoint = max(
        experiment.true_minus_deranged.smallest_passing_margin for experiment in qwen3
    )
    return row(
        "Native relay, natural (Qwen3)",
        f"${len(equivalent)}/{len(qwen3)}$ cells equivalent"
        f" within $\\pm{TOST_MARGIN_PP}$ points;"
        f" largest interval endpoint ${largest_endpoint:.2f}$;"
        f" {len(advantages)} detected advantage inside the margin: "
        + "; ".join(
            f"{experiment.label} {_true_minus_deranged(experiment)}" for experiment in advantages
        ),
    )


def _claim_nemo(analysis: Analysis) -> str:
    nemo = analysis.natural.select(natural_series("mistral-nemo"))
    return row(
        "Native relay, natural (Nemo-12B)",
        "true$-$deranged "
        + "; ".join(f"{experiment.task} {_true_minus_deranged(experiment)}" for experiment in nemo)
        + f" points against $\\pm{TOST_MARGIN_PP}$; Holm-adjusted TOST "
        + ", ".join(f"$p={p_value(experiment.holm_tost_p)}$" for experiment in nemo),
    )


def _claim_c2c(analysis: Analysis) -> str:
    registry = per_seed(analysis.c2c.true_minus_deranged.per_seed)
    prose = [
        100 * seed.risk_difference
        for seed in per_seed(analysis.c2c_prose.contrasts["true_minus_deranged"])
    ]
    return row(
        "C2C (cross-model projector)",
        "true-minus-deranged per seed (registry"
        f" {_per_seed_signed(registry)}"
        " points; prose"
        f" {_per_seed_signed(prose)})",
    )


def _claim_kvcomm(analysis: Analysis, primary: CalibratedReadout) -> str:
    return row(
        "KVComm (layer-selected relay)",
        "True$-$deranged"
        f" {_per_seed_signed(per_seed(analysis.kvcomm.true_minus_deranged.per_seed))}"
        " points; native calibrated true$-$intact at 8B"
        f" {inline_math(signed(primary.true_minus_intact.mean, 1))}",
    )


def claim_map(analysis: Analysis) -> list[str]:
    """The numbers of the claim-evidence map's pairing-readout column, one row per
    configuration."""
    primary = analysis.calibrated.rows[PRIMARY_ROW]
    return [
        _claim_calibrated(analysis, primary),
        _claim_qwen3(analysis),
        _claim_nemo(analysis),
        _claim_c2c(analysis),
        _claim_kvcomm(analysis, primary),
    ]


TABLES: dict[str, Callable[[Analysis], list[str]]] = {
    "main-calibrated": lambda analysis: calibrated(analysis, with_contrasts=False),
    "supplement-calibrated": lambda analysis: calibrated(analysis, with_contrasts=True),
    "natural": natural,
    "natural-full": natural_full,
    "boot": bootstrap,
    "seed-td": seed_true_deranged,
    "seed-zr": seed_zero_random,
    "prose-native": prose_native,
    "c2c-prose": c2c_prose,
    "norelay": no_relay,
    "llama": llama,
    "claimmap": claim_map,
}
"""Keyed by table label."""


def write_tables(analysis: Analysis, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, render in TABLES.items():
        (directory / f"{name}.tex").write_text("\n".join(render(analysis)) + "\n", encoding="utf-8")
