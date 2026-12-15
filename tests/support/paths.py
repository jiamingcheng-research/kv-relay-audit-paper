"""Repository paths shared by the test suites."""

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO / "experiments"
HLFR_EXPERIMENTS = EXPERIMENTS / "hlfr"
PRIMARY_EXPERIMENT = EXPERIMENTS / "receiver-necessity-qwen3-8b.toml"
DATASET = REPO / "data" / "receiver-necessity-qwen3.jsonl"
PROSE_DATASET = REPO / "data" / "receiver-necessity-prose-qwen3.jsonl"


RESULTS = REPO / "results"
FIXTURES = REPO / "tests/fixtures"
C2C_REGISTRY = EXPERIMENTS / "c2c/c2c-receiver-necessity.toml"
C2C_PROSE = EXPERIMENTS / "c2c/c2c-receiver-necessity-prose.toml"
KVCOMM_EXPERIMENT = EXPERIMENTS / "kvcomm/kvcomm-qwen3-8b.toml"


def copy_analysis_inputs(destination: Path) -> None:
    shutil.copytree(RESULTS / "aggregates", destination / "aggregates")
    shutil.copy(RESULTS / "gold-collisions.json", destination)
