"""Conservative, deterministic text preprocessing package for DocuMind AI."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_PREPROCESSOR_EXPORTS = frozenset(
    {
        "DEFAULT_APPROVED_PREPROCESSED_DIR",
        "DEFAULT_CONFIG_PATH",
        "DEFAULT_EXTRACTED_PAGES_PATH",
        "DEFAULT_EXTRACTION_MANIFEST_PATH",
        "DEFAULT_PREPROCESSED_PAGES_PATH",
        "DEFAULT_PREPROCESSING_MANIFEST_PATH",
        "DEFAULT_QUALITY_REPORT_PATH",
        "PREPROCESSING_ARTIFACT_NOT_READY",
        "PREPROCESSING_ARTIFACT_VERIFIED",
        "PREPROCESSING_SCHEMA_VERSION",
        "PAGE_PREP_STATUS_CLEANED",
        "PAGE_PREP_STATUS_CLEANED_WITH_WARNINGS",
        "PAGE_PREP_STATUS_EMPTY",
        "PAGE_PREP_STATUS_FAILED_SOURCE",
        "PreprocessingConfigError",
        "PreprocessingError",
        "PreprocessingWriteError",
        "TransformationTracker",
        "apply_unicode_normalization",
        "compose_offset_mappings",
        "compute_text_quality_metrics",
        "convert_latin_ligatures",
        "detect_unexpected_characters",
        "handle_conservative_noise",
        "load_and_validate_preprocessing_config",
        "normalize_excessive_blank_lines",
        "normalize_horizontal_whitespace",
        "normalize_leading_trailing_whitespace",
        "normalize_line_endings",
        "preprocess_corpus",
        "preprocess_page_record",
        "recover_original_span",
        "replace_non_breaking_spaces",
        "resolve_safe_preprocessing_output_paths",
        "validate_offset_mapping",
        "verify_preprocessing_artifacts",
    }
)

_PIPELINE_VALIDATOR_EXPORTS = frozenset(
    {
        "DATA_READINESS_SCHEMA_VERSION",
        "DEFAULT_APPROVED_REPORTS_DIR",
        "DEFAULT_DATA_READINESS_REPORT_PATH",
        "PipelineValidationError",
        "READINESS_STATUS_NOT_READY",
        "READINESS_STATUS_READY",
        "resolve_safe_readiness_report_path",
        "validate_end_to_end_pipeline",
        "validate_extraction_to_preprocessing_stage",
        "validate_manifest_to_extraction_stage",
        "validate_raw_to_manifest_stage",
        "verify_representative_evidence_recovery",
        "write_data_readiness_report",
    }
)

__all__ = sorted(_PREPROCESSOR_EXPORTS | _PIPELINE_VALIDATOR_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily expose symbols from submodules without breaking ``-m`` runs."""
    if name in _PREPROCESSOR_EXPORTS:
        module = import_module("app.preprocessing.text_preprocessor")
        return getattr(module, name)
    if name in _PIPELINE_VALIDATOR_EXPORTS:
        module = import_module("app.preprocessing.pipeline_validator")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
