"""Lightweight strategy registry and M03-D unified chunking readiness verifier (Task 1)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import sys
from typing import Any

from app.chunking.chunk_contracts import (
    CHUNKING_ARTIFACT_NOT_READY,
    CHUNKING_ARTIFACT_VERIFIED,
    CHUNKING_SCHEMA_VERSION,
    DEFAULT_APPROVED_CHUNKS_DIR,
    DEFAULT_APPROVED_REPORTS_DIR,
    DEFAULT_BASELINE_PATH,
    DEFAULT_CHUNKING_CONFIG_PATH,
    DEFAULT_DATA_READINESS_REPORT_PATH,
    DEFAULT_DOCUMENT_MANIFEST_PATH,
    DEFAULT_EXTRACTED_PAGES_PATH,
    DEFAULT_EXTRACTION_MANIFEST_PATH,
    DEFAULT_PREPROCESSED_PAGES_PATH,
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    DEFAULT_PREPROCESSING_MANIFEST_PATH,
    DEFAULT_QUALITY_REPORT_PATH,
    DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
    PROTECTED_UPSTREAM_FILENAMES,
    ChunkingConfigError,
    ChunkingError,
    ChunkingWriteError,
    _check_safe_dir,
    _resolve_single_chunk_target,
    load_and_validate_chunking_config,
    sha256_text,
    validate_chunk_record,
)
from app.chunking.chunking_pipeline import (
    _verify_upstream_readiness,
    load_verified_runs_from_config,
)
from app.chunking.fixed_size_chunker import (
    compute_page_interval_coverage,
    reconstruct_page_from_chunks,
)
from app.chunking.semantic_chunker import (
    DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH,
    SemanticProviderGuardError,
    chunk_page_semantically,
    guard_real_corpus_semantic_execution,
    load_semantic_chunking_config,
)
from app.embeddings.mock_embedding_provider import MockEmbeddingProvider
from app.ingestion.document_validator import (
    DEFAULT_CHUNK_SIZE,
    PathSecurityError,
    _atomic_write_json,
    _is_link_or_reparse_point,
    calculate_sha256,
)
from app.preprocessing.pipeline_validator import (
    _configure_utf8_streams,
    _resolve_inside_workspace,
    _resolve_workspace_root,
    _safe_rel_posix,
    _utc_now_iso,
)

UNIFIED_READINESS_SCHEMA_VERSION = "1.0.0"
DEFAULT_UNIFIED_READINESS_REPORT_PATH = (
    DEFAULT_APPROVED_REPORTS_DIR / "M03-D_CHUNKING_READINESS_REPORT.json"
)
_PROTECTED_NON_READINESS_REPORTS = frozenset(
    {
        "M02_DATA_READINESS_REPORT.json",
        "M03-A_CHUNKING_COMPARISON.json",
        "M03-B_CHUNKING_COMPARISON.json",
        "M03-C_SEMANTIC_DESIGN_REPORT.json",
        "M03-C-FIX-01_CORRECTION_REPORT.json",
    }
)

REGISTERED_STRATEGY_SPECS: tuple[dict[str, Any], ...] = (
    {
        "configuration_id": "FIXED_1000_0_V1",
        "config_source": "chunking",
        "qdrant_collection_name": "documind_fixed",
        "requires_real_embedding_provider": False,
    },
    {
        "configuration_id": "FIXED_1000_200_V1",
        "config_source": "chunking",
        "qdrant_collection_name": "documind_overlap",
        "requires_real_embedding_provider": False,
    },
    {
        "configuration_id": "RECURSIVE_1000_200_V1",
        "config_source": "recursive",
        "qdrant_collection_name": "documind_recursive",
        "requires_real_embedding_provider": False,
    },
    {
        "configuration_id": "SEMANTIC_1000_200_V2",
        "config_source": "semantic",
        "qdrant_collection_name": "documind_semantic",
        "requires_real_embedding_provider": True,
    },
)


@dataclass(frozen=True)
class StrategyRegistryEntry:
    """Validated metadata and workspace paths for one registered DocuMind chunking strategy."""

    configuration_id: str
    strategy: str
    qdrant_collection_name: str
    config_path: str
    config_file_sha256: str
    configuration_sha256: str
    output_subdir: str
    chunks_jsonl_path: str
    chunking_manifest_path: str
    chunks_jsonl_exists: bool
    chunking_manifest_exists: bool
    requires_real_embedding_provider: bool
    embedding_provider_status: str | None
    execution_readiness_state: str
    configuration: dict[str, Any]

    def to_dict(self, *, include_full_config: bool = False) -> dict[str, Any]:
        """Serialize registry entry to JSON-safe dict without redundant config bloat by default."""
        data = asdict(self)
        if not include_full_config:
            data.pop("configuration", None)
        return data


def _resolve_validated_semantic_config(
    semantic_config_path: Path,
    workspace_resolved: Path,
) -> tuple[dict[str, Any], str, Path]:
    resolved_sem = _resolve_inside_workspace(
        semantic_config_path, workspace_resolved, label="Semantic chunking config"
    )
    if _is_link_or_reparse_point(resolved_sem) or not resolved_sem.is_file():
        raise ChunkingConfigError(
            f"Semantic chunking config file is missing or unsafe: {resolved_sem.name}"
        )
    sem_cfg, sem_file_sha = load_semantic_chunking_config(resolved_sem)
    return sem_cfg, sem_file_sha, resolved_sem


def _assert_unique_registry_field(
    seen: set[str],
    value: str,
    field_label: str,
    config_id: str,
) -> None:
    if value in seen:
        raise ChunkingConfigError(
            f"Strategy registry isolation violation: duplicate {field_label} {value!r} on '{config_id}'."
        )
    seen.add(value)


def build_chunking_strategy_registry(
    *,
    chunking_config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
    recursive_config_path: Path = DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
    semantic_config_path: Path = DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH,
    chunks_dir: Path | None = None,
    workspace_root: Path | None = None,
    strategy_specs: tuple[dict[str, Any], ...] = REGISTERED_STRATEGY_SPECS,
) -> list[StrategyRegistryEntry]:
    """Build and strictly validate the unified DocuMind chunking strategy registry."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    chunks_root = (
        workspace_resolved / DEFAULT_APPROVED_CHUNKS_DIR
        if chunks_dir is None
        else _resolve_inside_workspace(chunks_dir, workspace_resolved, label="Chunks directory")
    )

    fixed_bundle, fixed_file_sha, fixed_cfg_resolved = load_and_validate_chunking_config(
        chunking_config_path, workspace_root=workspace_resolved
    )
    rec_bundle, rec_file_sha, rec_cfg_resolved = load_and_validate_chunking_config(
        recursive_config_path, workspace_root=workspace_resolved
    )
    sem_cfg, sem_file_sha, sem_cfg_resolved = _resolve_validated_semantic_config(
        semantic_config_path, workspace_resolved
    )

    sources = {
        "chunking": (fixed_bundle["configurations_by_id"], fixed_file_sha, fixed_cfg_resolved),
        "recursive": (rec_bundle["configurations_by_id"], rec_file_sha, rec_cfg_resolved),
        "semantic": ({sem_cfg["configuration_id"]: sem_cfg}, sem_file_sha, sem_cfg_resolved),
    }

    seen_ids: set[str] = set()
    seen_collections: set[str] = set()
    seen_subdirs: set[str] = set()
    seen_cfg_shas: set[str] = set()
    entries: list[StrategyRegistryEntry] = []

    for spec in strategy_specs:
        cid = spec["configuration_id"]
        collection = spec["qdrant_collection_name"]
        by_id, cfg_file_sha, cfg_path_res = sources[spec["config_source"]]
        if cid not in by_id:
            raise ChunkingConfigError(
                f"Registered configuration_id {cid!r} not found in '{cfg_path_res.name}'."
            )
        cfg = by_id[cid]
        subdir = str(cfg.get("output_subdir") or cid.lower())
        cfg_sha = str(cfg["configuration_sha256"])

        _assert_unique_registry_field(seen_ids, cid, "configuration_id", cid)
        _assert_unique_registry_field(seen_collections, collection, "qdrant_collection_name", cid)
        _assert_unique_registry_field(seen_subdirs, subdir, "output_subdir", cid)
        _assert_unique_registry_field(seen_cfg_shas, cfg_sha, "configuration_sha256", cid)

        jpath = chunks_root / subdir / "chunks.jsonl"
        mpath = chunks_root / subdir / "chunking_manifest.json"
        j_exists = jpath.is_file() and not _is_link_or_reparse_point(jpath)
        m_exists = mpath.is_file() and not _is_link_or_reparse_point(mpath)
        requires_emb = bool(spec["requires_real_embedding_provider"])
        emb_status = cfg.get("embedding_provider_status")

        if j_exists and m_exists:
            state = "ARTIFACT_READY"
        elif requires_emb:
            state = "PROVIDER_INDEPENDENT_READY_REAL_CHUNKS_NOT_GENERATED"
        else:
            state = "MISSING_ARTIFACTS"

        entries.append(
            StrategyRegistryEntry(
                configuration_id=cid,
                strategy=str(cfg["strategy"]),
                qdrant_collection_name=collection,
                config_path=_safe_rel_posix(cfg_path_res, workspace_resolved),
                config_file_sha256=cfg_file_sha,
                configuration_sha256=cfg_sha,
                output_subdir=subdir,
                chunks_jsonl_path=_safe_rel_posix(jpath, workspace_resolved),
                chunking_manifest_path=_safe_rel_posix(mpath, workspace_resolved),
                chunks_jsonl_exists=j_exists,
                chunking_manifest_exists=m_exists,
                requires_real_embedding_provider=requires_emb,
                embedding_provider_status=emb_status,
                execution_readiness_state=state,
                configuration=dict(cfg),
            )
        )

    return entries


def get_strategy_entry(
    configuration_id: str,
    **registry_kwargs: Any,
) -> StrategyRegistryEntry:
    """Fetch one validated StrategyRegistryEntry by configuration_id or raise ChunkingConfigError."""
    entries = build_chunking_strategy_registry(**registry_kwargs)
    for entry in entries:
        if entry.configuration_id == configuration_id:
            return entry
    raise ChunkingConfigError(
        f"Unknown registered strategy {configuration_id!r}; "
        f"available: {[e.configuration_id for e in entries]}."
    )


def _check_cross_collection_chunk_id_isolation(
    verified_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify streamed chunk_id sets across realized collections are completely disjoint."""
    union_ids: set[str] = set()
    collisions: list[dict[str, str]] = []
    per_collection_counts: dict[str, int] = {}

    for run in verified_runs:
        cid = run["configuration_id"]
        count = 0
        with Path(run["chunks_jsonl_path"]).open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                chunk_id = rec["chunk_id"]
                count += 1
                if chunk_id in union_ids and len(collisions) < 10:
                    collisions.append({"configuration_id": cid, "chunk_id": chunk_id})
                union_ids.add(chunk_id)
        per_collection_counts[cid] = count

    total_realized = sum(per_collection_counts.values())
    return {
        "isolated": len(collisions) == 0 and len(union_ids) == total_realized,
        "total_realized_chunks": total_realized,
        "combined_unique_chunk_ids": len(union_ids),
        "per_collection_streamed_counts": per_collection_counts,
        "cross_collection_collision_count": len(collisions),
        "collisions_sample": collisions,
    }


def verify_registered_collections_and_isolation(
    *,
    chunking_config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
    recursive_config_path: Path = DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
    preprocessed_pages_path: Path = DEFAULT_PREPROCESSED_PAGES_PATH,
    preprocessing_manifest_path: Path = DEFAULT_PREPROCESSING_MANIFEST_PATH,
    quality_report_path: Path = DEFAULT_QUALITY_REPORT_PATH,
    preprocessing_config_path: Path | None = DEFAULT_PREPROCESSING_CONFIG_PATH,
    extracted_pages_path: Path | None = DEFAULT_EXTRACTED_PAGES_PATH,
    extraction_manifest_path: Path | None = DEFAULT_EXTRACTION_MANIFEST_PATH,
    document_manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    baseline_path: Path | None = DEFAULT_BASELINE_PATH,
    readiness_report_path: Path | None = DEFAULT_DATA_READINESS_REPORT_PATH,
    chunks_dir: Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Verify upstream M01-M02 artifacts and all three existing chunk collections via existing validators."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    upstream_kwargs = {
        "preprocessed_pages_path": preprocessed_pages_path,
        "preprocessing_manifest_path": preprocessing_manifest_path,
        "quality_report_path": quality_report_path,
        "preprocessing_config_path": preprocessing_config_path,
        "extracted_pages_path": extracted_pages_path,
        "extraction_manifest_path": extraction_manifest_path,
        "document_manifest_path": document_manifest_path,
        "baseline_path": baseline_path,
        "readiness_report_path": readiness_report_path,
    }

    upstream = _verify_upstream_readiness(workspace_resolved=workspace_resolved, **upstream_kwargs)
    shared_kwargs = {**upstream_kwargs, "workspace_root": workspace_resolved}
    prep_manifest = upstream["preprocessing_manifest"]
    prep_inputs = prep_manifest.get("inputs", {})
    upstream_hashes = {
        "frozen_corpus_baseline_sha256": upstream["frozen_corpus_baseline_sha256"],
        "frozen_baseline_status": upstream["frozen_baseline_status"],
        "document_manifest_sha256": upstream["document_manifest_sha256"],
        "extracted_pages_jsonl_sha256": prep_inputs.get("extracted_pages_sha256"),
        "extraction_manifest_sha256": prep_inputs.get("extraction_manifest_sha256"),
        "preprocessing_config_sha256": prep_manifest.get("preprocessing_config_sha256"),
        "preprocessed_pages_sha256": upstream["preprocessed_pages_sha256"],
        "preprocessing_manifest_sha256": upstream["preprocessing_manifest_sha256"],
        "text_quality_report_sha256": upstream["text_quality_report_sha256"],
        "m02_readiness_report_sha256": upstream["m02_readiness_report_sha256"],
    }

    runs_m03a = load_verified_runs_from_config(
        chunking_config_path, chunks_dir=chunks_dir, **shared_kwargs
    )
    runs_m03b = load_verified_runs_from_config(
        recursive_config_path, chunks_dir=chunks_dir, **shared_kwargs
    )
    all_runs = [*runs_m03a, *runs_m03b]

    isolation = _check_cross_collection_chunk_id_isolation(all_runs)
    if not isolation["isolated"]:
        raise ChunkingError(
            "Cross-collection chunk_id isolation check failed: "
            f"{isolation['collisions_sample']}"
        )

    collection_summaries: dict[str, dict[str, Any]] = {}
    for run in all_runs:
        cid = run["configuration_id"]
        man = run["manifest"]
        pc = man["processed_counts"]
        cs = man["chunk_statistics"]
        collection_summaries[cid] = {
            "readiness_status": run["readiness_status"],
            "strategy": man["configuration"]["strategy"],
            "configuration_sha256": man["configuration_sha256"],
            "chunks_jsonl_sha256": run["chunks_jsonl_sha256"],
            "chunks_jsonl_size_bytes": run["chunks_jsonl_size_bytes"],
            "chunking_manifest_sha256": run["chunking_manifest_sha256"],
            "document_count": pc["document_count"],
            "page_count": pc["page_count"],
            "chunk_count": pc["chunk_count"],
            "unique_chunk_id_count": pc["unique_chunk_id_count"],
            "unique_source_character_coverage": cs["unique_source_character_coverage"],
            "repeated_source_character_coverage": cs["repeated_source_character_coverage"],
            "evidence_mapping_results": man["evidence_mapping_results"],
            "inherited_warning_summary": man["inherited_warning_summary"],
        }

    return {
        "upstream_hashes": upstream_hashes,
        "verified_collection_count": len(all_runs),
        "collections": collection_summaries,
        "cross_collection_isolation": isolation,
    }


def _make_synthetic_page(page_id: str, text: str) -> dict[str, Any]:
    text_len = len(text)
    text_sha = sha256_text(text)
    return {
        "preprocessing_schema_version": "1.0.0",
        "preprocessing_config_version": "1.0.0",
        "preprocessing_config_sha256": "0" * 64,
        "document_id": "synthetic_m03d_closure_doc",
        "page_id": page_id,
        "filename": "SYNTHETIC_TEST_ONLY.txt",
        "source_filename": "SYNTHETIC_TEST_ONLY.txt",
        "relative_path": "SYNTHETIC_TEST_ONLY/m03d_fixture",
        "source_relative_path": "SYNTHETIC_TEST_ONLY/m03d_fixture",
        "source_sha256": text_sha,
        "page_number": 1,
        "page_number_basis": "1_based_physical_pdf_page_index",
        "total_document_pages": 1,
        "title": "SYNTHETIC_TEST_ONLY V2 Fixture",
        "title_verification_status": "SYNTHETIC_TEST_ONLY",
        "document_type": "synthetic_test_only",
        "publication_identifier": "SYNTHETIC_TEST_ONLY",
        "source_url": None,
        "source_verification_status": "SYNTHETIC_TEST_ONLY",
        "license_status": "SYNTHETIC_TEST_ONLY",
        "original_extraction_status": "SYNTHETIC_TEST_ONLY",
        "original_text_sha256": text_sha,
        "cleaned_text": text,
        "cleaned_text_sha256": text_sha,
        "original_character_count": text_len,
        "cleaned_character_count": text_len,
        "is_empty_or_whitespace": not bool(text.strip()),
        "quality_warnings": ["SYNTHETIC_WARNING_PRESERVED"],
        "preprocessing_status": "PREPROCESSED",
        "span_mapping": {
            "format": "compact_half_open_codepoint_segments_v1",
            "original_length": text_len,
            "cleaned_length": text_len,
            "segment_count": 1,
            "segments": [[0, text_len, 0, text_len, "unchanged"]],
        },
    }


def _assert_synthetic_chunks_valid(
    chunks: list[dict[str, Any]],
    sem_cfg: dict[str, Any],
    page_rec: dict[str, Any],
) -> None:
    text = page_rec["cleaned_text"]
    intervals = [
        (int(ch["cleaned_start_offset"]), int(ch["cleaned_end_offset"]))
        for ch in chunks
    ]
    cov = compute_page_interval_coverage(intervals, len(text))
    if cov["uncovered_characters"] != 0:
        raise ChunkingError(
            f"Synthetic semantic V2 coverage gap on '{page_rec['page_id']}': {cov}."
        )
    recon = reconstruct_page_from_chunks(chunks, text)
    if recon:
        raise ChunkingError(
            f"Synthetic semantic V2 reconstruction error on '{page_rec['page_id']}': {recon}."
        )
    for ch in chunks:
        errs = validate_chunk_record(ch, expected_config=sem_cfg, page_record=page_rec)
        if errs:
            raise ChunkingError(
                f"Synthetic semantic V2 record validation failure on '{page_rec['page_id']}': {errs}."
            )


def verify_semantic_v2_synthetic_readiness(
    *,
    semantic_config_path: Path = DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Verify hardened semantic V2 configuration and behavior using in-memory synthetic fixtures only."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    sem_cfg, sem_file_sha, _ = _resolve_validated_semantic_config(
        semantic_config_path, workspace_resolved
    )

    guard_blocked_real = False
    try:
        guard_real_corpus_semantic_execution(
            MockEmbeddingProvider(
                vector_fn=lambda _i, _t: (1.0, 0.0),
                embedding_dimension=2,
            ),
            config=sem_cfg,
            allow_mock_for_synthetic_test=False,
        )
    except SemanticProviderGuardError:
        guard_blocked_real = True
    if not guard_blocked_real:
        raise ChunkingError(
            "Semantic V2 guard failed to block mock/unconfigured real-corpus execution."
        )

    topic_text = (
        "   \n\nTransformers rely heavily on self-attention layers to capture long-range dependencies across sequences cleanly. "
        "Multi-head self-attention projects queries, keys, and values into parallel representation subspaces across layers. "
        "Vector databases organize high-dimensional dense embeddings on disk for low-latency cosine similarity lookup cleanly. "
        "HNSW graphs bound nearest-neighbor search latency at scale over large indexed document collections."
    )
    topic_page = _make_synthetic_page("synthetic_m03d_p0001", topic_text)

    def _topic_vec(_idx: int, unit_text: str) -> tuple[float, float]:
        low = unit_text.lower()
        if "transformer" in low or "multi-head" in low:
            return (1.0, 0.0)
        return (0.0, 1.0)

    prov_a = MockEmbeddingProvider(
        vector_fn=_topic_vec,
        provider_id="synthetic_v2_prov_a",
        model_id="mock_bge_small_probe",
        model_revision="v2-a",
        embedding_dimension=2,
    )
    prov_b = MockEmbeddingProvider(
        vector_fn=_topic_vec,
        provider_id="synthetic_v2_prov_b",
        model_id="mock_bge_small_probe",
        model_revision="v2-b",
        embedding_dimension=2,
    )

    chunks_a = chunk_page_semantically(
        topic_page, prov_a, sem_cfg, sem_file_sha, allow_mock_for_synthetic_test=True
    )
    chunks_b = chunk_page_semantically(
        topic_page, prov_b, sem_cfg, sem_file_sha, allow_mock_for_synthetic_test=True
    )
    _assert_synthetic_chunks_valid(chunks_a, sem_cfg, topic_page)
    _assert_synthetic_chunks_valid(chunks_b, sem_cfg, topic_page)

    spans_a = [(c["cleaned_start_offset"], c["cleaned_end_offset"]) for c in chunks_a]
    spans_b = [(c["cleaned_start_offset"], c["cleaned_end_offset"]) for c in chunks_b]
    if len(chunks_a) < 2 or spans_a != spans_b:
        raise ChunkingError("Synthetic V2 dual-provider boundary check failed.")
    if chunks_a[0]["actual_overlap_with_previous"] != 0:
        raise ChunkingError("Synthetic V2 leading blank paragraph leaked overlap into chunk 0.")
    ids_a = {c["chunk_id"] for c in chunks_a}
    ids_b = {c["chunk_id"] for c in chunks_b}
    if ids_a & ids_b:
        raise ChunkingError("Synthetic V2 dual-provider execution collided on chunk_id.")

    ws_page = _make_synthetic_page("synthetic_m03d_ws_only", "   \n\t  \n ")
    ws_called = False

    def _forbid_ws(_idx: int, _t: str) -> tuple[float, float]:
        nonlocal ws_called
        ws_called = True
        raise AssertionError("Whitespace-only page must never invoke embedding provider.")

    ws_provider = MockEmbeddingProvider(
        vector_fn=_forbid_ws,
        provider_id="synthetic_ws_guard",
        model_id="mock_ws_guard",
        model_revision="1",
        embedding_dimension=2,
    )
    ws_chunks = chunk_page_semantically(
        ws_page, ws_provider, sem_cfg, sem_file_sha, allow_mock_for_synthetic_test=True
    )
    _assert_synthetic_chunks_valid(ws_chunks, sem_cfg, ws_page)
    if ws_called or len(ws_chunks) != 1 or not ws_chunks[0]["is_empty_or_whitespace"]:
        raise ChunkingError("Synthetic V2 whitespace-only page preservation check failed.")

    return {
        "classification": "SYNTHETIC_TEST_ONLY",
        "configuration_id": sem_cfg["configuration_id"],
        "config_file_sha256": sem_file_sha,
        "algorithm_configuration_sha256": sem_cfg["algorithm_configuration_sha256"],
        "algorithm_implementation_version": sem_cfg["algorithm_implementation_version"],
        "identity_schema_version": sem_cfg["identity_schema_version"],
        "similarity_threshold": sem_cfg["initial_similarity_threshold"],
        "embedding_provider_status": sem_cfg["embedding_provider_status"],
        "guard_blocks_unapproved_real_execution": guard_blocked_real,
        "topic_fixture_chunk_count": len(chunks_a),
        "topic_fixture_spans": [[s, e] for s, e in spans_a],
        "dual_provider_distinct_chunk_ids": len(ids_a & ids_b) == 0,
        "whitespace_only_fixture_chunk_count": len(ws_chunks),
        "whitespace_only_provider_called": ws_called,
        "all_synthetic_checks_passed": True,
    }


def generate_unified_chunking_readiness_report(
    *,
    chunking_config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
    recursive_config_path: Path = DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
    semantic_config_path: Path = DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH,
    preprocessed_pages_path: Path = DEFAULT_PREPROCESSED_PAGES_PATH,
    preprocessing_manifest_path: Path = DEFAULT_PREPROCESSING_MANIFEST_PATH,
    quality_report_path: Path = DEFAULT_QUALITY_REPORT_PATH,
    preprocessing_config_path: Path | None = DEFAULT_PREPROCESSING_CONFIG_PATH,
    extracted_pages_path: Path | None = DEFAULT_EXTRACTED_PAGES_PATH,
    extraction_manifest_path: Path | None = DEFAULT_EXTRACTION_MANIFEST_PATH,
    document_manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    baseline_path: Path | None = DEFAULT_BASELINE_PATH,
    readiness_report_path: Path | None = DEFAULT_DATA_READINESS_REPORT_PATH,
    chunks_dir: Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Run all M03-D closure checks cleanly and assemble the unified readiness report payload."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    registry = build_chunking_strategy_registry(
        chunking_config_path=chunking_config_path,
        recursive_config_path=recursive_config_path,
        semantic_config_path=semantic_config_path,
        chunks_dir=chunks_dir,
        workspace_root=workspace_resolved,
    )
    collections_ver = verify_registered_collections_and_isolation(
        chunking_config_path=chunking_config_path,
        recursive_config_path=recursive_config_path,
        preprocessed_pages_path=preprocessed_pages_path,
        preprocessing_manifest_path=preprocessing_manifest_path,
        quality_report_path=quality_report_path,
        preprocessing_config_path=preprocessing_config_path,
        extracted_pages_path=extracted_pages_path,
        extraction_manifest_path=extraction_manifest_path,
        document_manifest_path=document_manifest_path,
        baseline_path=baseline_path,
        readiness_report_path=readiness_report_path,
        chunks_dir=chunks_dir,
        workspace_root=workspace_resolved,
    )
    semantic_synthetic = verify_semantic_v2_synthetic_readiness(
        semantic_config_path=semantic_config_path,
        workspace_root=workspace_resolved,
    )

    sem_entry = next(e for e in registry if e.configuration_id == "SEMANTIC_1000_200_V2")
    real_sem_present = sem_entry.chunks_jsonl_exists or sem_entry.chunking_manifest_exists
    realized_ok = (
        collections_ver["verified_collection_count"] == 3
        and collections_ver["cross_collection_isolation"]["isolated"]
    )
    closed_ready = realized_ok and semantic_synthetic["all_synthetic_checks_passed"]

    return {
        "readiness_schema_version": UNIFIED_READINESS_SCHEMA_VERSION,
        "chunking_schema_version": CHUNKING_SCHEMA_VERSION,
        "milestone": "M03-D",
        "generated_at_utc": _utc_now_iso(),
        "upstream_readiness": collections_ver["upstream_hashes"],
        "strategy_registry": [e.to_dict() for e in registry],
        "realized_collections_verification": collections_ver,
        "semantic_v2_synthetic_verification": semantic_synthetic,
        "readiness_gates": {
            "M03_A_VERIFIED": (
                collections_ver["collections"].get("FIXED_1000_0_V1", {}).get("readiness_status")
                == CHUNKING_ARTIFACT_VERIFIED
                and collections_ver["collections"].get("FIXED_1000_200_V1", {}).get("readiness_status")
                == CHUNKING_ARTIFACT_VERIFIED
            ),
            "M03_B_VERIFIED": (
                collections_ver["collections"].get("RECURSIVE_1000_200_V1", {}).get("readiness_status")
                == CHUNKING_ARTIFACT_VERIFIED
            ),
            "M03_C_FIX_01_V2_SYNTHETIC_VERIFIED": semantic_synthetic["all_synthetic_checks_passed"],
            "CROSS_STRATEGY_ISOLATION_VERIFIED": collections_ver["cross_collection_isolation"]["isolated"],
            "UPSTREAM_M01_M02_VERIFIED": True,
            "REAL_SEMANTIC_CORPUS_CHUNKS_PRESENT": real_sem_present,
            "M03_D_CLOSED": closed_ready,
            "READY_FOR_M04_EMBEDDING_APPROVAL": closed_ready,
        },
        "verification_status": CHUNKING_ARTIFACT_VERIFIED if closed_ready else CHUNKING_ARTIFACT_NOT_READY,
    }


def _is_recognized_unified_readiness_report(candidate: Path) -> bool:
    required = {
        "readiness_schema_version",
        "chunking_schema_version",
        "strategy_registry",
        "realized_collections_verification",
        "readiness_gates",
    }
    try:
        obj = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(obj, dict) and required.issubset(obj.keys())


def write_unified_chunking_readiness_report(
    report: dict[str, Any],
    output_path: Path = DEFAULT_UNIFIED_READINESS_REPORT_PATH,
    *,
    approved_reports_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Safely and atomically write the unified M03-D chunking readiness report inside ``reports/``."""
    try:
        workspace_resolved = _resolve_workspace_root(workspace_root)
    except PathSecurityError as exc:
        raise ChunkingWriteError(str(exc)) from exc

    if Path(output_path).name in (_PROTECTED_NON_READINESS_REPORTS | PROTECTED_UPSTREAM_FILENAMES):
        raise ChunkingWriteError(
            f"Refusing to overwrite protected report/upstream file '{Path(output_path).name}'."
        )

    reports_raw = (
        workspace_resolved / DEFAULT_APPROVED_REPORTS_DIR
        if approved_reports_dir is None
        else Path(approved_reports_dir)
    )
    reports_resolved = _check_safe_dir(reports_raw, "Approved reports")
    if not reports_resolved.is_relative_to(workspace_resolved):
        raise ChunkingWriteError("Approved reports directory must reside inside workspace.")

    forbidden = (
        ("raw", _check_safe_dir(workspace_resolved / "data" / "raw", "Raw")),
        ("processed", _check_safe_dir(workspace_resolved / "data" / "processed", "Processed")),
        ("configs", _check_safe_dir(workspace_resolved / "configs", "Configs")),
    )
    target = _resolve_single_chunk_target(
        output_path,
        expected_suffix=".json",
        approved_resolved=reports_resolved,
        forbidden_dirs=forbidden,
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_unified_readiness_report,
        label="M03-D readiness report",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    return _atomic_write_json(report, target)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.chunking.strategy_registry",
        description="Verify M03-D chunking readiness, inspect strategy registry, and write unified report.",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_UNIFIED_READINESS_REPORT_PATH)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workspace-root", type=Path, default=None)
    parser.add_argument("--chunks-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for M03-D closure checks and unified chunking readiness report generation."""
    _configure_utf8_streams()
    args = _build_arg_parser().parse_args(argv)
    try:
        report = generate_unified_chunking_readiness_report(
            workspace_root=args.workspace_root,
            chunks_dir=args.chunks_dir,
        )
        out_info: dict[str, Any] = {
            "mode": "verify-only" if args.verify_only or not args.write_report else "write-report",
            "verification_status": report["verification_status"],
            "readiness_gates": report["readiness_gates"],
            "total_realized_chunks": report["realized_collections_verification"][
                "cross_collection_isolation"
            ]["total_realized_chunks"],
            "strategy_count": len(report["strategy_registry"]),
        }
        if args.write_report and not args.verify_only:
            written = write_unified_chunking_readiness_report(
                report,
                args.output,
                workspace_root=args.workspace_root,
                overwrite=args.overwrite,
            )
            out_info["report_path"] = str(written)
            out_info["report_sha256"] = calculate_sha256(written, chunk_size=DEFAULT_CHUNK_SIZE)
            out_info["report_size_bytes"] = written.stat().st_size
        print(json.dumps(out_info, indent=2, ensure_ascii=False))
        return 0 if report["readiness_gates"]["M03_D_CLOSED"] else 1
    except (ChunkingError, PathSecurityError, FileExistsError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "DEFAULT_UNIFIED_READINESS_REPORT_PATH",
    "REGISTERED_STRATEGY_SPECS",
    "StrategyRegistryEntry",
    "UNIFIED_READINESS_SCHEMA_VERSION",
    "build_chunking_strategy_registry",
    "generate_unified_chunking_readiness_report",
    "get_strategy_entry",
    "main",
    "verify_registered_collections_and_isolation",
    "verify_semantic_v2_synthetic_readiness",
    "write_unified_chunking_readiness_report",
]

if __name__ == "__main__":
    raise SystemExit(main())
