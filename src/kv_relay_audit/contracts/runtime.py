"""Runtime and experiment fields shared by ledger formats."""

from __future__ import annotations

from typing import Annotated, Generic

from pydantic import ConfigDict, Field

from kv_relay_audit.contracts.base import ContractModel, ModelT


class RuntimeEnvironment(ContractModel):
    python: str
    torch: str
    cuda_runtime: str | None
    transformers: str
    device: str
    """GPU model name, or the device type off GPU."""
    gpu_driver: str | None


class LedgerConfig(ContractModel, Generic[ModelT]):
    """Run ledgers store the experiment spec under the key ``cell``."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)
    experiment: Annotated[ModelT, Field(alias="cell")]
