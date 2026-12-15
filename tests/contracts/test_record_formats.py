from __future__ import annotations

import json
from collections import OrderedDict

import pytest
from pydantic import BaseModel

from kv_relay_audit.analysis.aggregate import ExperimentAggregate
from kv_relay_audit.analysis.collisions import GoldCollisions
from kv_relay_audit.contracts.c2c import C2CProseBatch, C2CRegistryBatch
from kv_relay_audit.contracts.hlfr import HLFRExperimentRecord, RandomTokenRecord
from kv_relay_audit.contracts.kvcomm import KVCommRecord
from kv_relay_audit.contracts.ledger import LedgerRecord
from tests.support.paths import FIXTURES


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("native", LedgerRecord),
        ("hlfr", HLFRExperimentRecord),
        ("random-token", RandomTokenRecord),
        ("c2c-registry", C2CRegistryBatch),
        ("c2c-prose", C2CProseBatch),
        ("kvcomm", KVCommRecord),
        ("aggregate", ExperimentAggregate),
        ("collisions", GoldCollisions),
    ],
)
def test_record_round_trip(name: str, model: type[BaseModel]) -> None:
    text = (FIXTURES / "records" / f"{name}.json").read_text()
    record = model.model_validate_json(text)
    expected = json.loads(text, object_pairs_hook=OrderedDict)
    assert json.loads(record.model_dump_json(), object_pairs_hook=OrderedDict) == expected
