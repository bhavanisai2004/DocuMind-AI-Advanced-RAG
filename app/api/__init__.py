"""DocuMind AI FastAPI backend package (lazy exports)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["BackendState", "app", "create_app"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        return getattr(import_module("app.api.main"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
