"""Every statistic of the bundled experiments, computed from the shipped aggregates.

``analyze`` reads ``aggregates/*.json`` and ``gold-collisions.json`` under a results
directory and returns the analysis document; the tables and figures render from it.
"""

from __future__ import annotations

import json
from pathlib import Path

from kv_relay_audit.analysis.aggregate import read_aggregates
from kv_relay_audit.analysis.collisions import read_collisions
from kv_relay_audit.report.design import (
    C2C_EXPERIMENT,
    C2C_PROSE_EXPERIMENT,
    FACTORIAL_EXPERIMENT,
    KVCOMM_EXPERIMENT,
    LATENT_ONLY_EXPERIMENT,
    LLAMA_EXPERIMENT,
    PROSE_EXPERIMENT,
    TEST_SPLIT_EXPERIMENT,
)
from kv_relay_audit.report.document import Analysis
from kv_relay_audit.report.hlfr import hlfr
from kv_relay_audit.report.natural import gsm8k_test_split, natural
from kv_relay_audit.report.receiver_necessity import (
    c2c_prose,
    calibrated,
    delivered_channel,
    factorial,
    latent_only,
    llama,
    prose,
)


def analyze(results: Path) -> Analysis:
    experiments = read_aggregates(results / "aggregates")
    collisions = read_collisions(results / "gold-collisions.json")
    return Analysis(
        calibrated=calibrated(experiments),
        factorial=factorial(experiments[FACTORIAL_EXPERIMENT]),
        latent_only=latent_only(experiments[LATENT_ONLY_EXPERIMENT]),
        prose=prose(experiments[PROSE_EXPERIMENT]),
        natural=natural(experiments),
        test_split=gsm8k_test_split(experiments[TEST_SPLIT_EXPERIMENT]),
        kvcomm=delivered_channel(experiments[KVCOMM_EXPERIMENT]),
        c2c=delivered_channel(experiments[C2C_EXPERIMENT]),
        c2c_prose=c2c_prose(experiments[C2C_PROSE_EXPERIMENT]),
        llama=llama(experiments[LLAMA_EXPERIMENT]),
        hlfr=hlfr(experiments),
        gold_collisions={entry.experiment: entry.collisions for entry in collisions.experiments},
    )


def write_analysis(analysis: Analysis, path: Path) -> None:
    """The standard library writes the floats, so each keeps its shortest repr."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(analysis.model_dump(by_alias=True), indent=1) + "\n"
    path.write_text(text, encoding="utf-8")


def read_analysis(path: Path) -> Analysis:
    return Analysis.model_validate_json(path.read_bytes())
