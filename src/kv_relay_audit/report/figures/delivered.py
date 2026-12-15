"""One asymmetry test across delivered channels. Per seed, true minus deranged
(filled diamonds) beside true minus zero (open circles) for the native relay, the KVComm
port and the C2C projector on the same calibrated construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from kv_relay_audit.report.design import PRIMARY_ROW
from kv_relay_audit.report.document import Analysis, Contrast, per_seed
from kv_relay_audit.report.figures.style import ARROW, COLUMN_WIDTH_IN, MINUS

BLUE = "#0072B2"
REF = "0.45"
GREY = "0.40"
DY_TD = 0.02
DY_TZ = -0.26
DY_LABEL = 0.34
SEED_DODGE = [-0.05, 0.0, 0.05]
"""A small vertical stagger per seed keeps equal values visible as separate markers."""
LABEL_BBOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.2}


X_MIN, X_MAX = -8, 103


@dataclass(frozen=True)
class Channel:
    label: str
    true_minus_deranged: list[float]
    true_minus_zero: list[float]

    @classmethod
    def of(cls, label: str, true_minus_deranged: Contrast, true_minus_zero: Contrast) -> Channel:
        return cls(
            label, per_seed(true_minus_deranged.per_seed), per_seed(true_minus_zero.per_seed)
        )


def _draw_channel(axes: Axes, channel: Channel, y: float) -> None:
    axes.text(
        X_MIN + 2,
        y + DY_LABEL,
        channel.label,
        ha="left",
        va="center",
        fontsize=9,
        color="black",
        bbox=LABEL_BBOX,
        zorder=5,
    )
    for value, dodge in zip(channel.true_minus_zero, SEED_DODGE, strict=True):
        axes.plot(value, y + DY_TZ + dodge, "o", ms=3.4, mfc="none", mec=REF, mew=0.8, zorder=3)
    for value, dodge in zip(channel.true_minus_deranged, SEED_DODGE, strict=True):
        axes.plot(value, y + DY_TD + dodge, "D", ms=3.8, mfc=BLUE, mec=BLUE, mew=0.6, zorder=4)


def _label_contrasts(axes: Axes, channel: Channel, y: float) -> None:
    """Name both markers once, beside the channel listed last."""
    for x, dy, text, color in (
        (max(channel.true_minus_deranged), DY_TD, "true " + MINUS + " deranged", BLUE),
        (
            max(channel.true_minus_zero),
            DY_TZ,
            "true " + MINUS + " zero (total cache contrast)",
            REF,
        ),
    ):
        axes.text(
            x + 3,
            y + dy,
            text,
            ha="left",
            va="center",
            fontsize=9,
            color=color,
            bbox=LABEL_BBOX,
            zorder=5,
        )


def delivered(analysis: Analysis) -> Figure:
    native = analysis.calibrated.rows[PRIMARY_ROW]
    channels = [
        Channel.of(
            "LatentMAS native (Qwen3-8B)", native.true_minus_deranged, native.true_minus_zero
        ),
        Channel.of(
            "KVComm port (Qwen3-8B)",
            analysis.kvcomm.true_minus_deranged,
            analysis.kvcomm.true_minus_zero,
        ),
        Channel.of(
            "C2C released projector (Qwen2.5-7B" + ARROW + "Qwen3-8B)",
            analysis.c2c.true_minus_deranged,
            analysis.c2c.true_minus_zero,
        ),
    ]
    ys = np.arange(len(channels))[::-1] * 1.0

    figure = Figure(figsize=(COLUMN_WIDTH_IN, 2.35))
    axes = figure.add_axes((0.045, 0.215, 0.935, 0.775))
    axes.set_xlim(X_MIN, X_MAX)
    axes.set_ylim(-0.56, len(channels) - 1 + 0.62)
    for x in (20, 40, 60, 80, 100):
        axes.axvline(x, color="0.90", lw=0.5, zorder=1)
    axes.axvline(0, color=GREY, lw=0.7, zorder=2)

    for channel, y in zip(channels, ys, strict=True):
        _draw_channel(axes, channel, y)

    axes.set_yticks([])
    axes.set_xticks([0, 20, 40, 60, 80, 100])
    axes.set_xlabel("Effect on receiver accuracy (percentage points)")
    axes.spines[["top", "right", "left"]].set_visible(False)

    _label_contrasts(axes, channels[-1], ys[-1])
    return figure
