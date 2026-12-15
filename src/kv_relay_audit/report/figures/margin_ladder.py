"""Margin sensitivity ladder. Per natural experiment, the unadjusted 90% t interval (thick
bar, seed-mean diamond) and the hierarchical bootstrap 95% interval (thin bar) against
the tightening margins inside the +/-2.8 band."""

from __future__ import annotations

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from kv_relay_audit.report.design import TIGHTER_MARGINS_PP, TOST_MARGIN_PP
from kv_relay_audit.report.document import Analysis
from kv_relay_audit.report.figures.style import COLUMN_WIDTH_IN, DAGGER, INK

BLUE = "#3465a4"
ORANGE = "#e07b00"
BOOT_DY = 0.22
MARGIN = TOST_MARGIN_PP


def margin_ladder(analysis: Analysis) -> Figure:
    rows = list(analysis.natural.experiments.values())
    figure = Figure(figsize=(COLUMN_WIDTH_IN, 3.0))
    axes = figure.subplots()
    figure.subplots_adjust(left=0.28, right=0.985, top=0.875, bottom=0.135)
    ys = [len(rows) - 1 - index for index in range(len(rows))]

    axes.axvspan(-MARGIN, MARGIN, color="0.92", zorder=0)
    axes.axvline(0, color="0.35", lw=0.8, zorder=1)
    for margin in TIGHTER_MARGINS_PP:
        for sign in (-1, 1):
            axes.axvline(sign * margin, color="0.75", lw=0.5, ls=(0, (2, 2)), zorder=1)
    for sign in (-1, 1):
        axes.axvline(sign * MARGIN, color="0.45", lw=0.7, zorder=1)

    for experiment, y in zip(rows, ys, strict=True):
        contrast = experiment.true_minus_deranged
        axes.plot(
            experiment.bootstrap_ci95,
            [y - BOOT_DY, y - BOOT_DY],
            color=ORANGE,
            lw=0.9,
            alpha=0.85,
            zorder=2,
            solid_capstyle="round",
        )
        axes.plot(contrast.ci90, [y, y], color=BLUE, lw=1.8, zorder=3, solid_capstyle="round")
        axes.plot(
            contrast.mean,
            y,
            marker="D",
            ms=4.4,
            mfc=BLUE if experiment.verdict.equivalence else "white",
            mec=BLUE,
            mew=0.9,
            zorder=4,
        )

    axes.set_yticks(ys)
    axes.set_yticklabels(
        [
            experiment.label + ("" if experiment.verdict.equivalence else DAGGER)
            for experiment in rows
        ]
    )
    axes.set_ylim(-0.55, len(rows) - 0.35)
    axes.set_xlim(-4.0, 4.0)
    axes.set_xticks([-2.8, -2, -1, 0, 1, 2, 2.8])
    axes.set_xticklabels(["−2.8", "−2", "−1", "0", "1", "2", "2.8"])
    axes.set_xticks([-1.5, -0.5, 0.5, 1.5], minor=True)
    axes.tick_params(axis="x", which="minor", length=1.5)
    axes.tick_params(axis="y", length=0, pad=2)
    axes.tick_params(axis="x", length=2.5, pad=2)
    axes.set_xlabel("true − deranged (pp)", labelpad=2)
    for spine in ("top", "right", "left"):
        axes.spines[spine].set_visible(False)
    axes.spines["bottom"].set_color(INK)

    handles = [
        Line2D([], [], color=BLUE, lw=1.8, label="unadjusted 90% t CI"),
        Line2D([], [], color=ORANGE, lw=0.9, label="bootstrap 95% CI"),
        Line2D(
            [],
            [],
            marker="D",
            ms=4.0,
            mfc="white",
            mec=BLUE,
            mew=0.9,
            ls="none",
            label="not est." + DAGGER,
        ),
    ]
    axes.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.005),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=1.1,
        handletextpad=0.3,
        columnspacing=0.8,
        labelspacing=0.25,
        borderaxespad=0.0,
    )
    return figure
