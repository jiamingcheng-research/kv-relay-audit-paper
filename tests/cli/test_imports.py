from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path


def test_contracts_analysis_and_tables_do_not_load_model_dependencies(tmp_path: Path) -> None:
    from tests.support.paths import copy_analysis_inputs

    copy_analysis_inputs(tmp_path)
    subprocess.run([sys.executable, __file__, str(tmp_path)], check=True)


def _assert_lightweight(stage: str) -> None:
    loaded = {"torch", "transformers", "datasets"}.intersection(sys.modules)
    assert not loaded, (stage, loaded)


if __name__ == "__main__":
    import kv_relay_audit.contracts as contracts
    from kv_relay_audit.cli import main

    for module in pkgutil.iter_modules(contracts.__path__):
        importlib.import_module(f"kv_relay_audit.contracts.{module.name}")
    importlib.import_module("kv_relay_audit.tasks.receiver_necessity")
    importlib.import_module("kv_relay_audit.jsonl")
    _assert_lightweight("imports")
    for command in ("analyze", "tables"):
        main([command, "--results", sys.argv[1]])
        _assert_lightweight(command)
