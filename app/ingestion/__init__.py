"""Document ingestion and preliminary validation package for DocuMind AI."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_VALIDATOR_EXPORTS = frozenset(
    {
        "BASELINE_SCHEMA_VERSION",
        "BaselineWriteError",
        "DEFAULT_APPROVED_BASELINE_DIR",
        "DEFAULT_APPROVED_OUTPUT_DIR",
        "DEFAULT_BASELINE_PATH",
        "DEFAULT_CHUNK_SIZE",
        "MANIFEST_SCHEMA_VERSION",
        "ManifestWriteError",
        "PathSecurityError",
        "SUPPORTED_BASELINE_SCHEMA_VERSIONS",
        "build_manifest",
        "calculate_sha256",
        "check_pdf_end_marker",
        "check_pdf_header",
        "create_frozen_baseline",
        "discover_pdf_files",
        "generate_document_id",
        "resolve_safe_baseline_output_path",
        "resolve_safe_manifest_output_path",
        "resolve_safe_path",
        "validate_corpus",
        "validate_frozen_baseline_schema",
        "validate_single_document",
        "verify_against_frozen_baseline",
        "write_manifest",
    }
)

_EXTRACTOR_EXPORTS = frozenset(
    {
        "ARTIFACT_STATUS_NOT_READY",
        "ARTIFACT_STATUS_VERIFIED",
        "CORPUS_STATUS_EXTRACTED_OK",
        "CORPUS_STATUS_EXTRACTED_WITH_WARNINGS",
        "CORPUS_STATUS_FAILED",
        "CORPUS_STATUS_PARTIALLY_EXTRACTED",
        "DEFAULT_APPROVED_EXTRACTED_DIR",
        "DEFAULT_EXTRACTION_MANIFEST_PATH",
        "DEFAULT_EXTRACTION_MODE",
        "DEFAULT_PAGES_JSONL_PATH",
        "DOC_STATUS_ENCRYPTED_OR_UNSUPPORTED",
        "DOC_STATUS_EXTRACTED",
        "DOC_STATUS_EXTRACTED_WITH_EMPTY_PAGES",
        "DOC_STATUS_PARSING_FAILED",
        "DOC_STATUS_PARTIAL_PAGE_FAILURES",
        "DOC_STATUS_RESOURCE_LIMIT_EXCEEDED",
        "DOC_STATUS_SOURCE_INTEGRITY_MISMATCH",
        "EXTRACTION_SCHEMA_VERSION",
        "ExtractionError",
        "ExtractionLimits",
        "ExtractionWriteError",
        "PAGE_STATUS_EMPTY_OR_WHITESPACE",
        "PAGE_STATUS_EXTRACTED",
        "PAGE_STATUS_FAILED",
        "extract_corpus",
        "extract_embedded_pdf_metadata",
        "extract_pdf_document",
        "generate_page_id",
        "load_and_validate_document_manifest",
        "resolve_safe_extraction_output_paths",
        "verify_corpus_readiness_for_extraction",
        "verify_extraction_artifacts",
    }
)

__all__ = sorted(_VALIDATOR_EXPORTS | _EXTRACTOR_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily expose symbols from submodules without breaking ``-m`` runs."""
    if name in _VALIDATOR_EXPORTS:
        module = import_module("app.ingestion.document_validator")
        return getattr(module, name)
    if name in _EXTRACTOR_EXPORTS:
        module = import_module("app.ingestion.pdf_extractor")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
