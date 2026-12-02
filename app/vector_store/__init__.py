"""Persistent local Qdrant vector store integrations for DocuMind AI (Task 6)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "DEFAULT_QDRANT_STORAGE_PATH",
    "DOCUMIND_POINT_UUID_NAMESPACE",
    "QdrantVectorStoreManager",
    "SearchHit",
    "VectorStoreError",
    "chunk_id_to_point_uuid",
    "index_all_registered_collections",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public symbols without triggering runpy warnings on `python -m`."""
    if name in __all__:
        module = import_module("app.vector_store.qdrant_store")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
