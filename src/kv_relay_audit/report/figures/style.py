"""Shared figure style: one 3.3125 in column, 9 pt serif, 0.6 pt axes."""

from __future__ import annotations

COLUMN_WIDTH_IN = 3.3125
INK = "0.2"
MINUS = "−"
DAGGER = "†"
PM = "±"
ARROW = "→"

STYLE = {
    "pdf.fonttype": 42,
    "pdf.use14corefonts": False,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times"],
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "lines.linewidth": 0.6,
}
"""The rcParams every figure is drawn and saved under."""
