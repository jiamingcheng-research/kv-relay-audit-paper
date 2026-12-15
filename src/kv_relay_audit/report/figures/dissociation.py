"""One estimand (true minus deranged), two regimes. A forest plot of seed contrasts
and seed means, the natural block magnified in an embedded inset with its unadjusted
90% t intervals against the margin."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from kv_relay_audit.report.design import DERANGED, TOST_MARGIN_PP, TRUE
from kv_relay_audit.report.document import Analysis, Contrast, short_label
from kv_relay_audit.report.figures.style import COLUMN_WIDTH_IN, DAGGER, MINUS, PM

BLUE = "#0072B2"
ORANGE = "#B34700"
GREY = "0.40"
BEAM = "0.55"
MARGIN = TOST_MARGIN_PP
X_MIN, X_MAX = -8.5, 97
ZOOM_X0, ZOOM_X1 = -5.6, 5.6
"""The natural block's range on the main axes, magnified in the inset."""
INSET_X0, INSET_X1 = 30.0, 96.5
"""Where the inset sits, in the main axes' data coordinates."""


@dataclass(frozen=True)
class Row:
    label: str
    per_seed: Sequence[float]
    mean: float
    filled: bool


@dataclass(frozen=True)
class Layout:
    calibrated_ys: NDArray[Any]
    natural_ys: NDArray[Any]

    @property
    def calibrated_header_y(self) -> float:
        return self.calibrated_ys[0] + 0.95

    @property
    def natural_header_y(self) -> float:
        return self.natural_ys[0] + 1.35

    @property
    def y_limits(self) -> tuple[float, float]:
        return self.natural_ys[-1] - 0.75, self.calibrated_header_y + 0.5

    @property
    def natural_block(self) -> tuple[float, float]:
        return self.natural_ys[-1] - 0.55, self.natural_ys[0] + 0.55

    @classmethod
    def of(cls, calibrated_rows: int, natural_rows: int) -> Layout:
        natural_ys = np.arange(natural_rows)[::-1]
        return cls(
            calibrated_ys=np.arange(calibrated_rows)[::-1] + natural_rows + 2.75,
            natural_ys=natural_ys,
        )


def _calibrated_row(label: str, contrast: Contrast) -> Row:
    return Row(label, contrast.in_seed_order, contrast.seed_order_mean, True)


def _calibrated_rows(analysis: Analysis) -> list[Row]:
    return [
        *(
            _calibrated_row(short_label(readout.label), readout.true_minus_deranged)
            for readout in analysis.calibrated.rows.values()
        ),
        _calibrated_row("Prose QA (8B)", analysis.prose.count_contrast(TRUE, DERANGED)),
    ]


def _natural_rows(analysis: Analysis) -> list[tuple[Row, tuple[float, float]]]:
    return [
        (
            Row(
                experiment.label + ("" if experiment.verdict.equivalence else " " + DAGGER),
                experiment.true_minus_deranged.per_seed,
                experiment.true_minus_deranged.mean,
                experiment.verdict.equivalence,
            ),
            experiment.true_minus_deranged.ci90,
        )
        for experiment in analysis.natural.experiments.values()
    ]


def _draw_rows(axes: Axes, rows: Sequence[Row], ys, color: str, *, halo: bool) -> None:
    for row, y in zip(rows, ys, strict=True):
        axes.plot(
            row.mean,
            y,
            "D",
            ms=4.4,
            mfc=color if row.filled else "white",
            mec=color,
            mew=0.9,
            zorder=4,
        )
        values = row.per_seed
        if halo:
            axes.plot(
                values, [y] * len(values), "o", ms=2.4, mfc="none", mec="white", mew=0.9, zorder=5
            )
        axes.plot(values, [y] * len(values), "o", ms=2.4, mfc="none", mec=color, mew=0.7, zorder=6)


def _draw_background(axes: Axes, layout: Layout) -> None:
    for rows_ys in (layout.calibrated_ys, layout.natural_ys):
        for index, y in enumerate(rows_ys):
            if index % 2 == 0:
                axes.axhspan(y - 0.5, y + 0.5, color="0.965", zorder=0)
    for rows_ys in (layout.calibrated_ys, layout.natural_ys):
        y0, y1 = rows_ys[-1] - 0.55, rows_ys[0] + 0.55
        for x in (20, 40, 60, 80):
            axes.plot([x, x], [y0, y1], color="0.90", lw=0.5, zorder=1)
        axes.plot([0, 0], [y0, y1], color=GREY, lw=0.7, zorder=2)


def _draw_regimes(
    axes: Axes, layout: Layout, calibrated: Sequence[Row], natural: Sequence[Row]
) -> None:
    _draw_rows(axes, calibrated, layout.calibrated_ys, BLUE, halo=True)
    _draw_rows(axes, natural, layout.natural_ys, ORANGE, halo=True)
    for row, y in zip(calibrated, layout.calibrated_ys, strict=True):
        axes.text(
            min(row.per_seed) - 2.5,
            y,
            f"+{row.mean:.0f}",
            ha="right",
            va="center",
            fontsize=9,
            color=BLUE,
        )
    for text, y, color in (
        ("Calibrated regime " + MINUS + " native relay", layout.calibrated_header_y, BLUE),
        ("Natural regime", layout.natural_header_y, ORANGE),
    ):
        axes.text(
            X_MIN + 1.0, y, text, ha="left", va="center", fontsize=9, color=color, fontweight="bold"
        )


def _label_axes(axes: Axes, layout: Layout, rows: Sequence[Row]) -> None:
    axes.set_yticks(np.concatenate([layout.calibrated_ys, layout.natural_ys]))
    axes.set_yticklabels([row.label for row in rows])
    axes.set_xticks([0, 20, 40, 60, 80])
    axes.set_xlabel("True " + MINUS + " deranged (percentage points)")
    axes.spines[["top", "right"]].set_visible(False)


def _draw_zoom_beam(axes: Axes, layout: Layout) -> None:
    block_y0, block_y1 = layout.natural_block
    axes.add_patch(
        Rectangle(
            (ZOOM_X0, block_y0),
            ZOOM_X1 - ZOOM_X0,
            block_y1 - block_y0,
            fill=False,
            ec=GREY,
            lw=0.7,
            zorder=6,
        )
    )
    axes.add_patch(
        Rectangle(
            (ZOOM_X1, block_y0),
            INSET_X0 - ZOOM_X1,
            block_y1 - block_y0,
            facecolor=BEAM,
            alpha=0.12,
            edgecolor="none",
            zorder=0.5,
        )
    )
    for y in (block_y0, block_y1):
        axes.plot([ZOOM_X1, INSET_X0], [y, y], color=BEAM, lw=0.7, alpha=0.8, zorder=1.5)


def _add_inset(figure: Figure, axes: Axes, layout: Layout) -> Axes:
    position = axes.get_position()
    y_min, y_max = layout.y_limits
    block_y0, block_y1 = layout.natural_block

    def fig_x(data_x: float) -> float:
        return position.x0 + (data_x - X_MIN) / (X_MAX - X_MIN) * position.width

    def fig_y(data_y: float) -> float:
        return position.y0 + (data_y - y_min) / (y_max - y_min) * position.height

    return figure.add_axes(
        (
            fig_x(INSET_X0),
            fig_y(block_y0),
            fig_x(INSET_X1) - fig_x(INSET_X0),
            fig_y(block_y1) - fig_y(block_y0),
        )
    )


def _draw_inset(
    inset: Axes,
    layout: Layout,
    natural: Sequence[Row],
    intervals: Sequence[tuple[float, float]],
) -> None:
    inset.set_facecolor("white")
    inset.axvspan(-MARGIN, MARGIN, color="0.93", zorder=0)
    inset.axvline(0, color=GREY, lw=0.7, zorder=1)
    for ci90, y in zip(intervals, layout.natural_ys, strict=True):
        inset.plot(list(ci90), [y, y], "-", color=ORANGE, lw=0.9, zorder=3, solid_capstyle="round")
    _draw_rows(inset, natural, layout.natural_ys, ORANGE, halo=False)
    inset.set_xlim(ZOOM_X0, ZOOM_X1)
    inset.set_xticks([-4, -2, 0, 2, 4])
    inset.set_ylim(*layout.natural_block)
    inset.set_yticks([])
    inset.xaxis.tick_top()
    inset.xaxis.set_label_position("top")
    inset.set_xlabel("pp (zoom)", labelpad=2.5)
    inset.text(
        -0.35,
        layout.natural_ys[0] + 0.12,
        PM + f"{MARGIN} pp",
        ha="right",
        va="center",
        fontsize=9,
        color="0.35",
    )


def dissociation(analysis: Analysis) -> Figure:
    calibrated = _calibrated_rows(analysis)
    natural_with_intervals = _natural_rows(analysis)
    natural = [row for row, _ in natural_with_intervals]
    layout = Layout.of(len(calibrated), len(natural))

    figure = Figure(figsize=(COLUMN_WIDTH_IN, 3.55))
    axes = figure.add_axes((0.27, 0.155, 0.715, 0.835))
    axes.set_xlim(X_MIN, X_MAX)
    axes.set_ylim(*layout.y_limits)

    _draw_background(axes, layout)
    _draw_regimes(axes, layout, calibrated, natural)
    _label_axes(axes, layout, [*calibrated, *natural])
    _draw_zoom_beam(axes, layout)
    inset = _add_inset(figure, axes, layout)
    _draw_inset(inset, layout, natural, [ci90 for _, ci90 in natural_with_intervals])
    figure.text(
        0.985,
        0.012,
        DAGGER + " no detected advantage; equivalence not established",
        fontsize=9,
        color="0.35",
        ha="right",
    )
    return figure
