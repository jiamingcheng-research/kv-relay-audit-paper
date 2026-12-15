"""Receiver-only placement. Per experiment with a no-relay arm, five lanes on one accuracy
scale (no-relay seeds, no-relay mean, zero, deranged, true); the MedQA row splits its
total cache contrast into zero to no-relay, no-relay to deranged, and deranged to true."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from kv_relay_audit.report.design import NATURAL_DERANGED, NATURAL_TRUE, NATURAL_ZERO, NO_RELAY
from kv_relay_audit.report.document import Analysis, NaturalReadout, per_seed
from kv_relay_audit.report.figures.style import COLUMN_WIDTH_IN, INK

BLUE = "#3465a4"
ORANGE = "#e07b00"
GREEN = "#2e7d32"
STACK_DY = 0.09
ANNOTATED_EXPERIMENT = "medqa-qwen3-8b"
"""The row whose total cache contrast the figure splits."""


@dataclass(frozen=True)
class Marker:
    shape: str
    size: float
    face: str
    edge: str
    edge_width: float = 1.0
    alpha: float = 1.0

    def plot(self, axes: Axes, x: float, y: float, *, zorder: float) -> None:
        axes.plot(
            x,
            y,
            ls="none",
            marker=self.shape,
            ms=self.size,
            mfc=self.face,
            mec=self.edge,
            mew=self.edge_width,
            alpha=self.alpha,
            zorder=zorder,
        )

    def handle(self, label: str) -> Line2D:
        return Line2D(
            [],
            [],
            ls="none",
            marker=self.shape,
            ms=self.size,
            mfc=self.face,
            mec=self.edge,
            mew=self.edge_width,
            alpha=self.alpha,
            label=label,
        )


@dataclass(frozen=True)
class Lane:
    label: str
    offset: float
    """From the row's center."""
    marker: Marker


SEED_LANE = Lane("no-relay seed", 0.36, Marker("o", 2.6, GREEN, "none", alpha=0.85))
MEAN_LANES = {
    NO_RELAY: Lane("no-relay mean", 0.18, Marker("D", 4.2, GREEN, GREEN)),
    NATURAL_ZERO: Lane("zero", 0.0, Marker("v", 4.2, "white", "0.3")),
    NATURAL_DERANGED: Lane("deranged", -0.18, Marker("s", 4.0, "white", ORANGE)),
    NATURAL_TRUE: Lane("true", -0.36, Marker("o", 4.2, "white", BLUE)),
}
"""Keyed by the arm whose mean accuracy the lane places."""


def _draw_row(axes: Axes, experiment: NaturalReadout, y: float, *, shaded: bool) -> None:
    if shaded:
        axes.axhspan(y - 0.46, y + 0.46, color="0.955", zorder=0)
    stacked: Counter[float] = Counter()
    for value in per_seed(experiment.accuracy_pct[NO_RELAY]):
        SEED_LANE.marker.plot(
            axes, value, y + SEED_LANE.offset + stacked[value] * STACK_DY, zorder=2
        )
        stacked[value] += 1
    for arm, lane in MEAN_LANES.items():
        lane.marker.plot(axes, experiment.mean_accuracy_pct[arm], y + lane.offset, zorder=3)


def _split_contrast(axes: Axes, experiment: NaturalReadout, y_arrow: float) -> None:
    zero, no_relay_mean, deranged, true = (
        experiment.mean_accuracy_pct[arm]
        for arm in (NATURAL_ZERO, NO_RELAY, NATURAL_DERANGED, NATURAL_TRUE)
    )
    for x0, x1 in ((zero, no_relay_mean), (no_relay_mean, deranged)):
        axes.annotate(
            "",
            xy=(x1, y_arrow),
            xytext=(x0, y_arrow),
            arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.6},
        )
    axes.annotate(
        f"{experiment.mean_difference(NATURAL_TRUE, NATURAL_DERANGED):+.2f} pp",
        xy=((deranged + true) / 2, y_arrow),
        xytext=(true + 1.6, y_arrow - 0.20),
        fontsize=9,
        color=INK,
        ha="left",
        va="top",
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.5},
    )
    axes.text(
        (zero + no_relay_mean) / 2,
        y_arrow - 0.18,
        f"{experiment.mean_difference(NO_RELAY, NATURAL_ZERO):.2f} pp",
        fontsize=9,
        color=INK,
        ha="center",
        va="top",
    )
    axes.text(
        (no_relay_mean + deranged) / 2,
        y_arrow - 0.62,
        f"{experiment.mean_difference(NATURAL_DERANGED, NO_RELAY):.2f} pp",
        fontsize=9,
        color=INK,
        ha="center",
        va="top",
    )


def _style_axes(axes: Axes, ys: Sequence[float], labels: Sequence[str]) -> None:
    axes.set_yticks(ys)
    axes.set_yticklabels(labels)
    axes.set_ylim(-1.95, 4.60)
    axes.set_xlim(58, 101)
    axes.set_xticks([60, 70, 80, 90, 100])
    axes.tick_params(axis="y", length=0, pad=2)
    axes.tick_params(axis="x", length=2.5, pad=2)
    axes.set_xlabel("accuracy (%)", labelpad=2)
    for spine in ("top", "right", "left"):
        axes.spines[spine].set_visible(False)
    axes.spines["bottom"].set_color(INK)
    axes.legend(
        handles=[lane.marker.handle(lane.label) for lane in (SEED_LANE, *MEAN_LANES.values())],
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.005),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=0.9,
        handletextpad=0.3,
        columnspacing=0.8,
        labelspacing=0.25,
        borderaxespad=0.0,
    )


def no_relay(analysis: Analysis) -> Figure:
    experiments = analysis.natural.run_alone
    figure = Figure(figsize=(COLUMN_WIDTH_IN, 3.1))
    axes = figure.subplots()
    figure.subplots_adjust(left=0.20, right=0.975, top=0.855, bottom=0.12)
    ys = {name: len(experiments) - 1 - index for index, name in enumerate(experiments)}
    for index, (name, experiment) in enumerate(experiments.items()):
        _draw_row(axes, experiment, ys[name], shaded=index % 2 == 0)
    _split_contrast(axes, experiments[ANNOTATED_EXPERIMENT], ys[ANNOTATED_EXPERIMENT] - 0.72)
    _style_axes(
        axes,
        list(ys.values()),
        [experiment.label for experiment in experiments.values()],
    )
    return figure
