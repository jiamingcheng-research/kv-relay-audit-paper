from __future__ import annotations

from pathlib import Path

import pytest

from kv_relay_audit.analysis.collisions import ExperimentCollisions, read_collisions
from kv_relay_audit.cli import main
from tests.support.experiments import write_natural_experiment
from tests.support.paths import PRIMARY_EXPERIMENT


def test_collisions_counts_the_donors_of_each_batch(tmp_path: Path) -> None:
    # The last row of each batch shares its gold only with that batch's first row.
    indices = (
        index for batch in range(25) for index in [*range(batch * 20, batch * 20 + 19), batch * 20]
    )
    spec = write_natural_experiment(
        tmp_path, "gsm8k-qwen3-8b", tmp_path / "unused", indices=indices
    )
    out = tmp_path / "collisions.json"
    main(["collisions", str(spec), "--out", str(out)])
    assert read_collisions(out).experiments == (
        ExperimentCollisions(experiment="gsm8k-qwen3-8b", examples=500, collisions=25),
    )


def test_collisions_rejects_a_calibrated_experiment(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a natural-regime experiment"):
        main(["collisions", str(PRIMARY_EXPERIMENT), "--out", str(tmp_path / "collisions.json")])
