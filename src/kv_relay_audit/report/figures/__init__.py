"""Render the data figures from ``analysis.json`` with matplotlib."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

from kv_relay_audit.report.document import Analysis
from kv_relay_audit.report.figures.delivered import delivered
from kv_relay_audit.report.figures.dissociation import dissociation
from kv_relay_audit.report.figures.margin_ladder import margin_ladder
from kv_relay_audit.report.figures.no_relay import no_relay
from kv_relay_audit.report.figures.style import STYLE

FIGURES: dict[str, Callable[[Analysis], Figure]] = {
    "fig2-dissociation": dissociation,
    "fig3-delivered": delivered,
    "figS1-margin-ladder": margin_ladder,
    "figS2-norelay-placement": no_relay,
}
"""Keyed by output file name."""


def write_figures(analysis: Analysis, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        for name, render in FIGURES.items():
            render(analysis).savefig(directory / f"{name}.pdf", metadata={"CreationDate": None})
