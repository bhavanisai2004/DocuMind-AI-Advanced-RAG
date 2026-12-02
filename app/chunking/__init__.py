"""Deterministic, provenance-preserving document chunking package for DocuMind AI (M03-A / M03-C)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_CONTRACT_EXPORTS = frozenset(
    {
        "APPROVED_STRATEGIES",
        "CANONICAL_RECURSIVE_SEPARATORS",
        "CHUNKING_ARTIFACT_NOT_READY",
        "CHUNKING_ARTIFACT_VERIFIED",
        "CHUNKING_SCHEMA_VERSION",
        "DEFAULT_APPROVED_CHUNKS_DIR",
        "DEFAULT_APPROVED_REPORTS_DIR",
        "DEFAULT_BASELINE_PATH",
        "DEFAULT_CHUNKING_CONFIG_PATH",
        "DEFAULT_COMPARISON_REPORT_PATH",
        "DEFAULT_DATA_READINESS_REPORT_PATH",
        "DEFAULT_DOCUMENT_MANIFEST_PATH",
        "DEFAULT_EXTRACTED_PAGES_PATH",
        "DEFAULT_EXTRACTION_MANIFEST_PATH",
        "DEFAULT_PREPROCESSED_PAGES_PATH",
        "DEFAULT_PREPROCESSING_CONFIG_PATH",
        "DEFAULT_PREPROCESSING_MANIFEST_PATH",
        "DEFAULT_QUALITY_REPORT_PATH",
        "DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH",
        "DEFAULT_RECURSIVE_COMPARISON_REPORT_PATH",
        "EVIDENCE_STATUS_CONSERVATIVE_COVERING",
        "EVIDENCE_STATUS_EXACT_DIRECT",
        "EVIDENCE_STATUS_EXACT_SHIFTED",
        "MEASUREMENT_UNIT_CODEPOINTS",
        "OVERLAP_POLICY_COMPLETE_UNITS",
        "SEMANTIC_ALGORITHM_IMPLEMENTATION_VERSION",
        "SEMANTIC_IDENTITY_SCHEMA_VERSION",
        "STRATEGY_FIXED_SIZE",
        "STRATEGY_FIXED_SIZE_OVERLAP",
        "STRATEGY_RECURSIVE",
        "STRATEGY_SEMANTIC",
        "ChunkingConfigError",
        "ChunkingError",
        "ChunkingWriteError",
        "build_chunk_record",
        "classify_evidence_mapping",
        "compute_configuration_sha256",
        "compute_semantic_execution_fingerprint",
        "generate_chunk_id",
        "load_and_validate_chunking_config",
        "resolve_safe_chunking_output_paths",
        "resolve_safe_comparison_report_path",
        "sha256_text",
        "validate_chunk_record",
        "validate_single_chunk_configuration",
    }
)

_FIXED_CHUNKER_EXPORTS = frozenset(
    {
        "chunk_preprocessed_page_record",
        "chunk_text_window_ranges",
        "compute_page_interval_coverage",
        "count_boundary_splits",
        "reconstruct_page_from_chunks",
    }
)

_RECURSIVE_CHUNKER_EXPORTS = frozenset(
    {
        "chunk_preprocessed_page_recursively",
        "find_separator_cuts",
        "merge_and_overlap_leaf_units",
        "recursive_split_interval",
    }
)

_SEMANTIC_EXPORTS = frozenset(
    {
        "DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH",
        "HISTORICAL_SEMANTIC_CHUNKING_CONFIG_PATH",
        "STRATEGY_SEMANTIC",
        "SemanticChunkingError",
        "SemanticConfigError",
        "SemanticProviderGuardError",
        "chunk_page_semantically",
        "guard_real_corpus_semantic_execution",
        "load_semantic_chunking_config",
        "validate_semantic_configuration",
    }
)

_SEGMENTER_EXPORTS = frozenset(
    {
        "reconstruct_from_intervals",
        "segment_into_sentence_intervals",
        "validate_intervals_cover_text",
    }
)

_SIMILARITY_EXPORTS = frozenset(
    {
        "COSINE_BOUND_TOLERANCE",
        "MIN_SUPPORTED_NORMAL_NORM",
        "MIN_SUPPORTED_NORMAL_PRODUCT",
        "SemanticSimilarityError",
        "adjacent_cosine_similarities",
        "cosine_distance",
        "cosine_similarity",
        "dot_product",
        "validate_vector",
        "validate_vector_pair",
        "vector_magnitude",
    }
)

_PIPELINE_EXPORTS = frozenset(
    {
        "compare_chunking_configurations",
        "load_verified_runs_from_config",
        "run_all_chunking_configurations",
        "run_chunking_configuration",
        "verify_chunking_artifacts",
        "write_chunking_comparison_report",
    }
)

_REGISTRY_EXPORTS = frozenset(
    {
        "DEFAULT_UNIFIED_READINESS_REPORT_PATH",
        "REGISTERED_STRATEGY_SPECS",
        "StrategyRegistryEntry",
        "UNIFIED_READINESS_SCHEMA_VERSION",
        "build_chunking_strategy_registry",
        "generate_unified_chunking_readiness_report",
        "get_strategy_entry",
        "run_semantic_chunking_pipeline",
        "verify_registered_collections_and_isolation",
        "verify_semantic_chunking_artifacts",
        "verify_semantic_v2_synthetic_readiness",
        "write_unified_chunking_readiness_report",
    }
)

__all__ = sorted(
    _CONTRACT_EXPORTS
    | _FIXED_CHUNKER_EXPORTS
    | _RECURSIVE_CHUNKER_EXPORTS
    | _PIPELINE_EXPORTS
    | _REGISTRY_EXPORTS
    | _SEMANTIC_EXPORTS
    | _SEGMENTER_EXPORTS
    | _SIMILARITY_EXPORTS
)


def __getattr__(name: str) -> Any:
    """Lazily expose package symbols without causing circular imports during ``-m`` runs."""
    if name in _CONTRACT_EXPORTS:
        return getattr(import_module("app.chunking.chunk_contracts"), name)
    if name in _FIXED_CHUNKER_EXPORTS:
        return getattr(import_module("app.chunking.fixed_size_chunker"), name)
    if name in _RECURSIVE_CHUNKER_EXPORTS:
        return getattr(import_module("app.chunking.recursive_chunker"), name)
    if name in _PIPELINE_EXPORTS:
        return getattr(import_module("app.chunking.chunking_pipeline"), name)
    if name in _REGISTRY_EXPORTS:
        if name in ("run_semantic_chunking_pipeline", "verify_semantic_chunking_artifacts"):
            return getattr(import_module("app.chunking.semantic_pipeline"), name)
        return getattr(import_module("app.chunking.strategy_registry"), name)
    if name in _SEMANTIC_EXPORTS:
        return getattr(import_module("app.chunking.semantic_chunker"), name)
    if name in _SEGMENTER_EXPORTS:
        return getattr(import_module("app.chunking.sentence_segmenter"), name)
    if name in _SIMILARITY_EXPORTS:
        return getattr(import_module("app.chunking.semantic_similarity"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
