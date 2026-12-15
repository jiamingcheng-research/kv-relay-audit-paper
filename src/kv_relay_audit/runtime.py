"""The software stack and device a run records with its ledger; needs only torch and
transformers, so every runtime that writes a ledger can import it."""

from __future__ import annotations

import platform
import subprocess

import torch
import transformers

from kv_relay_audit.contracts.runtime import RuntimeEnvironment


def _gpu_driver() -> str:
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "--id=0"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def runtime_environment(device: torch.device) -> RuntimeEnvironment:
    on_gpu = device.type == "cuda"
    return RuntimeEnvironment(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        transformers=transformers.__version__,
        device=torch.cuda.get_device_name(device) if on_gpu else device.type,
        gpu_driver=_gpu_driver() if on_gpu else None,
    )
