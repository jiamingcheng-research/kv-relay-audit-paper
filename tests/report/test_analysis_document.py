from __future__ import annotations

from pathlib import Path

from kv_relay_audit.report import ANALYSIS_FILE
from kv_relay_audit.report.analyze import analyze, read_analysis, write_analysis
from tests.support.paths import RESULTS, copy_analysis_inputs


def test_the_analysis_writes_the_shipped_file_byte_for_byte(tmp_path: Path) -> None:
    copy_analysis_inputs(tmp_path)
    shipped = (RESULTS / ANALYSIS_FILE).read_bytes()

    write_analysis(analyze(tmp_path), tmp_path / "analyzed.json")
    write_analysis(read_analysis(RESULTS / ANALYSIS_FILE), tmp_path / "reread.json")

    assert (tmp_path / "analyzed.json").read_bytes() == shipped
    assert (tmp_path / "reread.json").read_bytes() == shipped
