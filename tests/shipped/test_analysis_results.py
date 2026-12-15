"""The shipped analysis, tables and figures regenerate from the shipped aggregates."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from kv_relay_audit.analysis.aggregate import read_aggregate
from kv_relay_audit.cli import main
from kv_relay_audit.report import ANALYSIS_FILE, FIGURES_DIR, TABLES_DIR
from kv_relay_audit.report.analyze import analyze, read_analysis
from kv_relay_audit.report.figures import FIGURES
from kv_relay_audit.report.tables import write_tables
from tests.support.paths import RESULTS, copy_analysis_inputs


def test_shipped_analysis_regenerates_even_with_a_renamed_aggregate(tmp_path: Path) -> None:
    copy_analysis_inputs(tmp_path)
    directory = tmp_path / "aggregates"
    (directory / "gsm8k-qwen3-8b.json").rename(directory / "renamed.json")
    assert analyze(tmp_path) == read_analysis(RESULTS / ANALYSIS_FILE)


def test_the_shipped_tables_regenerate_from_the_analysis(tmp_path: Path) -> None:
    write_tables(read_analysis(RESULTS / ANALYSIS_FILE), tmp_path)

    shipped = sorted(path.name for path in (RESULTS / TABLES_DIR).glob("*.tex"))
    assert sorted(path.name for path in tmp_path.glob("*.tex")) == shipped
    for name in shipped:
        assert (tmp_path / name).read_text() == (RESULTS / TABLES_DIR / name).read_text(), name


def test_the_figures_command_renders_every_data_figure(tmp_path: Path) -> None:
    (tmp_path / ANALYSIS_FILE).parent.mkdir()
    shutil.copy(RESULTS / ANALYSIS_FILE, tmp_path / ANALYSIS_FILE)

    main(["figures", "--results", str(tmp_path)])

    assert sorted(path.stem for path in (tmp_path / FIGURES_DIR).glob("*.pdf")) == sorted(FIGURES)


def test_duplicate_aggregate_reports_both_sources(tmp_path: Path) -> None:
    directory = tmp_path / "aggregates"
    directory.mkdir()
    source = RESULTS / "aggregates/gsm8k-qwen3-8b.json"
    first, second = directory / "first.json", directory / "second.json"
    shutil.copy(source, first)
    shutil.copy(source, second)
    with pytest.raises(ValueError, match="duplicate aggregate") as error:
        analyze(tmp_path)
    assert read_aggregate(source).name in str(error.value)
    assert str(first) in str(error.value)
    assert str(second) in str(error.value)
