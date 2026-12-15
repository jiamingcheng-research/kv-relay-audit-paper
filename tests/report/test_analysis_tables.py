from __future__ import annotations

import pytest

from kv_relay_audit.analysis.statistics import Verdict
from kv_relay_audit.report.tables import verdict_cell


@pytest.mark.parametrize(
    ("verdict", "cell"),
    [
        (Verdict(equivalence=False, detection="advantage"), "adv."),
        (Verdict(equivalence=False, detection="deficit"), "def."),
    ],
)
def test_a_detection_without_equivalence_has_a_table_cell(verdict: Verdict, cell: str) -> None:
    """The shipped tables cover the other verdicts."""
    assert verdict_cell(verdict) == cell
