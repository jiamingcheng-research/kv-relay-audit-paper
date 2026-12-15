"""Import modules from upstream checkouts without installing them."""

from __future__ import annotations

import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType


def import_from_checkout(checkout: Path, name: str) -> ModuleType:
    """Import a module from this checkout, rejecting copies found elsewhere."""
    checkout = checkout.resolve()
    entry = str(checkout)
    sys.path.insert(0, entry)
    try:
        spec = find_spec(name)
        if spec is None:
            raise ModuleNotFoundError(f"No module named {name!r} in {checkout}", name=name)
        origin = spec.origin
        if origin is None or not Path(origin).resolve().is_relative_to(checkout):
            raise ImportError(f"{name!r} resolves to {origin!r}, not under {checkout}", name=name)
        return import_module(name)
    finally:
        sys.path.remove(entry)
