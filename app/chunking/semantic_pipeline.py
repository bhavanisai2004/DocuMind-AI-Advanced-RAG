"""Streaming M04 semantic chunking corpus pipeline and verification for SEMANTIC_1000_200_V2 (Task 4)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
import tempfile
import time
from statistics import median
from typing import Any

from app.chunking.chunk_contracts import (
    CHUNKING_ARTIFACT_NOT_READY,
    CHUNKING_ARTIFACT_VERIFIED,
    CHUNKING_SCHEMA_VERSION,
    DEFAULT_APPROVED_CHUNKS_DIR,
    DEFAULT_BASELINE_PATH,
    DEFAULT_DATA_READINESS_REPORT_PATH,
    DEFAULT_DOCUMENT_MANIFEST_PATH,
    DEFAULT_EXTRACTED_PAGES_PATH,
    DEFAULT_EXTRACTION_MANIFEST_PATH,
    DEFAULT_PREPROCESSED_PAGES_PATH,
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    DEFAULT_PREPROCESSING_MANIFEST_PATH,
    DEFAULT_QUALITY_REPORT_PATH,
    EVIDENCE_STATUS_CONSERVATIVE_COVERING,
    EVIDENCE_STATUS_EXACT_DIRECT,
    EVIDENCE_STATUS_EXACT_SHIFTED,
    ChunkingError,
    compute_semantic_execution_fingerprint,
    resolve_safe_chunking_output_paths,
    validate_chunk_record,
)
from app.chunking.chunking_pipeline import _verify_upstream_readiness
from app.chunking.fixed_size_chunker import (
    compute_page_interval_coverage,
    count_boundary_splits,
    reconstruct_page_from_chunks,
)
from app.chunking.semantic_chunker import (
    DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH,
    SemanticProviderGuardError,
    chunk_page_semantically,
    guard_real_corpus_semantic_execution,
    load_semantic_chunking_config,
)
from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_CONFIGURED,
    EmbeddingProvider,
)
from app.embeddings.fastembed_provider import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CPU_THREADS,
    DEFAULT_EMBEDDING_CACHE_DB_PATH,
    DEFAULT_FASTEMBED_CACHE_DIR,
    DEFAULT_FASTEMBED_MODEL_ID,
    OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
    PURPOSE_SEMANTIC_SENTENCE,
    FastEmbedProvider,
    get_process_memory_metrics,
)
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


def _runtime_semantic_config(sem_cfg: dict[str, Any], provider: EmbeddingProvider) -> dict[str, Any]:
    """Attach live CONFIGURED status only when paired with a verified non-mock provider."""
    if provider is None or provider.metadata.is_mock:
        raise SemanticProviderGuardError(
            "Real corpus semantic chunking requires an authorized non-mock EmbeddingProvider."
        )
    if provider.metadata.provider_status != EMBEDDING_PROVIDER_STATUS_CONFIGURED:
        raise SemanticProviderGuardError(
            f"Provider {provider.metadata.provider_id!r} must have status CONFIGURED."
        )
    runtime_cfg = dict(sem_cfg)
    runtime_cfg["embedding_provider_status"] = EMBEDDING_PROVIDER_STATUS_CONFIGURED
    guard_real_corpus_semantic_execution(
        provider, config=runtime_cfg, allow_mock_for_synthetic_test=False
    )
    return runtime_cfg


def _default_semantic_paths(chunks_root: Path, cfg_id: str) -> tuple[Path, Path]:
    subdir = chunks_root / cfg_id.lower()
    return subdir / "chunks.jsonl", subdir / "chunking_manifest.json"


def run_semantic_chunking_pipeline(
    provider: EmbeddingProvider,
    *,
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
    approved_chunks_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute real semantic chunking over all preprocessed pages sequentially and publish manifest."""
    started = time.perf_counter()
    workspace_resolved = _resolve_workspace_root(workspace_root)
    sem_cfg_res = _resolve_inside_workspace(
        semantic_config_path, workspace_resolved, label="Semantic chunking config"
    )
    sem_cfg_raw, sem_file_sha = load_semantic_chunking_config(sem_cfg_res)
    exec_cfg = _runtime_semantic_config(sem_cfg_raw, provider)

    upstream = _verify_upstream_readiness(
        workspace_resolved=workspace_resolved,
        preprocessed_pages_path=preprocessed_pages_path,
        preprocessing_manifest_path=preprocessing_manifest_path,
        quality_report_path=quality_report_path,
        preprocessing_config_path=preprocessing_config_path,
        extracted_pages_path=extracted_pages_path,
        extraction_manifest_path=extraction_manifest_path,
        document_manifest_path=document_manifest_path,
        baseline_path=baseline_path,
        readiness_report_path=readiness_report_path,
    )

    chunks_root = (
        workspace_resolved / DEFAULT_APPROVED_CHUNKS_DIR
        if approved_chunks_dir is None
        else Path(approved_chunks_dir)
    )
    j_target, m_target = _default_semantic_paths(chunks_root, exec_cfg["configuration_id"])
    res_jsonl, res_manifest = resolve_safe_chunking_output_paths(
        j_target,
        m_target,
        approved_chunks_dir=approved_chunks_dir,
        workspace_root=workspace_resolved,
        overwrite=overwrite,
    )
    res_jsonl.parent.mkdir(parents=True, exist_ok=True)
    res_manifest.parent.mkdir(parents=True, exist_ok=True)

    jsonl_preexisted = res_jsonl.exists()
    manifest_preexisted = res_manifest.exists()
    tmp_jsonl_path: Path | None = None
    jsonl_published_fresh = False

    event_start_idx = (
        len(provider.windowed_events) if hasattr(provider, "windowed_events") else 0
    )

    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".documind_sem_chunks_",
            suffix=".jsonl.tmp",
            dir=str(res_jsonl.parent),
        )
        tmp_jsonl_path = Path(tmp_name)

        page_count = 0
        chunked_page_count = 0
        total_chunks = 0
        chunk_lengths: list[int] = []
        total_words = 0
        total_unique_cov = 0
        total_repeated_cov = 0
        empty_chunks_count = 0
        whitespace_only_chunks_count = 0
        whitespace_only_chunk_ids: list[str] = []
        empty_source_page_ids: list[str] = []
        whitespace_only_page_ids: list[str] = []
        inherited_warning_page_ids: set[str] = set()
        inherited_warnings_count = 0
        seen_chunk_ids: set[str] = set()
        evidence_counts: Counter[str] = Counter()
        boundary_reason_counts: Counter[str] = Counter()
        adjacent_overlaps: list[int] = []
        short_final_chunks = 0
        short_tail_multi = 0
        total_internal_boundaries = 0
        total_sentence_splits = 0
        total_mid_word_splits = 0
        per_doc: dict[str, dict[str, Any]] = {}

        with open(fd, "w", encoding="utf-8", newline="\n") as out_fh:
            with upstream["resolved_preprocessed_pages"].open("r", encoding="utf-8") as in_fh:
                for raw_ln in in_fh:
                    s = raw_ln.strip()
                    if not s:
                        continue
                    page_rec = json.loads(s)
                    page_count += 1
                    pid = page_rec["page_id"]
                    did = page_rec["document_id"]
                    p_text = page_rec["cleaned_text"]

                    if did not in per_doc:
                        per_doc[did] = {
                            "document_id": did,
                            "filename": page_rec["filename"],
                            "processed_page_count": 0,
                            "chunk_count": 0,
                            "source_cleaned_characters": 0,
                            "unique_covered_characters": 0,
                            "repeated_characters": 0,
                            "chunk_lengths": [],
                            "adjacent_overlaps": [],
                            "potential_sentence_boundary_splits": 0,
                            "mid_word_boundary_splits": 0,
                            "pages_with_inherited_warnings_count": 0,
                            "inherited_warnings_count": 0,
                        }
                    dstat = per_doc[did]
                    dstat["processed_page_count"] += 1
                    dstat["source_cleaned_characters"] += len(p_text)

                    warns = page_rec.get("quality_warnings", [])
                    if warns:
                        inherited_warning_page_ids.add(pid)
                        inherited_warnings_count += len(warns)
                        dstat["pages_with_inherited_warnings_count"] += 1
                        dstat["inherited_warnings_count"] += len(warns)

                    if p_text == "":
                        empty_source_page_ids.append(pid)
                        continue
                    if not p_text.strip():
                        whitespace_only_page_ids.append(pid)

                    page_chunks = chunk_page_semantically(
                        page_rec,
                        provider,
                        exec_cfg,
                        sem_file_sha,
                        allow_mock_for_synthetic_test=False,
                    )
                    if not page_chunks:
                        raise ChunkingError(f"Non-empty page '{pid}' produced zero semantic chunks.")

                    intervals = [
                        (int(c["cleaned_start_offset"]), int(c["cleaned_end_offset"]))
                        for c in page_chunks
                    ]
                    cov = compute_page_interval_coverage(intervals, len(p_text))
                    if cov["uncovered_characters"] != 0:
                        raise ChunkingError(
                            f"Semantic coverage gap on '{pid}': {cov['uncovered_characters']} uncovered chars."
                        )
                    recon = reconstruct_page_from_chunks(page_chunks, p_text)
                    if recon:
                        raise ChunkingError(f"Semantic reconstruction mismatch on '{pid}': {recon[:3]}")

                    total_unique_cov += cov["unique_covered_characters"]
                    total_repeated_cov += cov["repeated_characters"]
                    dstat["unique_covered_characters"] += cov["unique_covered_characters"]
                    dstat["repeated_characters"] += cov["repeated_characters"]
                    chunked_page_count += 1

                    max_sz = int(exec_cfg["maximum_chunk_size"])
                    if len(page_chunks[-1]["chunk_text"]) < max_sz:
                        short_final_chunks += 1
                        if len(page_chunks) > 1:
                            short_tail_multi += 1

                    if len(page_chunks) > 1:
                        splits = count_boundary_splits(p_text, intervals)
                        sent_sp = splits["potential_sentence_boundary_splits"]
                        mid_sp = splits["mid_word_boundary_splits"]
                        total_internal_boundaries += splits["internal_boundary_count"]
                        total_sentence_splits += sent_sp
                        total_mid_word_splits += mid_sp
                        dstat["potential_sentence_boundary_splits"] += sent_sp
                        dstat["mid_word_boundary_splits"] += mid_sp
                        for c_item in page_chunks[1:]:
                            ov = int(c_item["actual_overlap_with_previous"])
                            adjacent_overlaps.append(ov)
                            dstat["adjacent_overlaps"].append(ov)

                    for ch in page_chunks:
                        rec_errs = validate_chunk_record(
                            ch, expected_config=exec_cfg, page_record=page_rec
                        )
                        if rec_errs:
                            raise ChunkingError(
                                f"Semantic chunk validation failure on '{ch.get('chunk_id')}': {rec_errs[:3]}"
                            )
                        cid = ch["chunk_id"]
                        if cid in seen_chunk_ids:
                            raise ChunkingError(f"Duplicate semantic chunk_id: {cid!r}.")
                        seen_chunk_ids.add(cid)

                        c_len = int(ch["character_count"])
                        chunk_lengths.append(c_len)
                        dstat["chunk_lengths"].append(c_len)
                        dstat["chunk_count"] += 1
                        total_chunks += 1
                        total_words += int(ch["word_count"])
                        evidence_counts[ch["evidence_mapping_status"]] += 1
                        reason_prefix = str(ch["semantic_boundary_reason"]).split(":", 1)[0]
                        boundary_reason_counts[reason_prefix] += 1
                        if c_len == 0:
                            empty_chunks_count += 1
                        elif ch["is_empty_or_whitespace"]:
                            whitespace_only_chunks_count += 1
                            whitespace_only_chunk_ids.append(cid)

                        out_fh.write(json.dumps(ch, ensure_ascii=False) + "\n")

        tmp_jsonl_path.replace(res_jsonl)
        tmp_jsonl_path = None
        jsonl_published_fresh = True

        chunks_jsonl_sha = calculate_sha256(res_jsonl, chunk_size=DEFAULT_CHUNK_SIZE)
        jsonl_size_bytes = res_jsonl.stat().st_size

        doc_summaries = []
        for did in sorted(per_doc.keys()):
            d = per_doc[did]
            clens = d["chunk_lengths"]
            d_ovs = d["adjacent_overlaps"]
            src_ch = d["source_cleaned_characters"]
            doc_summaries.append(
                {
                    "document_id": did,
                    "filename": d["filename"],
                    "processed_page_count": d["processed_page_count"],
                    "chunk_count": d["chunk_count"],
                    "source_cleaned_characters": src_ch,
                    "unique_covered_characters": d["unique_covered_characters"],
                    "repeated_characters": d["repeated_characters"],
                    "overlap_duplication_ratio": round(d["repeated_characters"] / src_ch, 6) if src_ch else 0.0,
                    "average_chunk_length": round(sum(clens) / len(clens), 2) if clens else 0.0,
                    "median_chunk_length": round(float(median(clens)), 2) if clens else 0.0,
                    "potential_sentence_boundary_splits": d["potential_sentence_boundary_splits"],
                    "mid_word_boundary_splits": d["mid_word_boundary_splits"],
                    "actual_adjacent_overlap_stats": {
                        "transition_count": len(d_ovs),
                        "minimum": min(d_ovs) if d_ovs else 0,
                        "maximum": max(d_ovs) if d_ovs else 0,
                        "average": round(sum(d_ovs) / len(d_ovs), 2) if d_ovs else 0.0,
                        "median": round(float(median(d_ovs)), 2) if d_ovs else 0.0,
                    },
                    "pages_with_inherited_warnings_count": d["pages_with_inherited_warnings_count"],
                    "inherited_warnings_count": d["inherited_warnings_count"],
                }
            )

        prov_fp = provider.metadata.compute_provider_fingerprint()
        exec_fp = compute_semantic_execution_fingerprint(exec_cfg["algorithm_configuration_sha256"], prov_fp)
        run_win_events = (
            provider.windowed_events[event_start_idx:]
            if hasattr(provider, "windowed_events")
            else []
        )
        duration = round(time.perf_counter() - started, 6)
        mem_now = get_process_memory_metrics()

        manifest: dict[str, Any] = {
            "chunking_schema_version": CHUNKING_SCHEMA_VERSION,
            "chunking_config_version": exec_cfg.get("schema_version", CHUNKING_SCHEMA_VERSION),
            "generated_at_utc": _utc_now_iso(),
            "processing_duration_seconds": duration,
            "configuration_id": exec_cfg["configuration_id"],
            "configuration_sha256": exec_cfg["configuration_sha256"],
            "algorithm_configuration_sha256": exec_cfg["algorithm_configuration_sha256"],
            "chunking_config_file_sha256": sem_file_sha,
            "semantic_execution_fingerprint": exec_fp,
            "configuration": exec_cfg,
            "provider_metadata": provider.metadata.to_dict(),
            "inputs": {
                "preprocessed_pages_sha256": upstream["preprocessed_pages_sha256"],
                "preprocessing_manifest_sha256": upstream["preprocessing_manifest_sha256"],
                "text_quality_report_sha256": upstream["text_quality_report_sha256"],
                "document_manifest_sha256": upstream["document_manifest_sha256"],
                "frozen_corpus_baseline_sha256": upstream["frozen_corpus_baseline_sha256"],
                "m02_readiness_report_sha256": upstream["m02_readiness_report_sha256"],
            },
            "processed_counts": {
                "document_count": len(per_doc),
                "page_count": page_count,
                "chunked_page_count": chunked_page_count,
                "empty_source_pages_count": len(empty_source_page_ids),
                "whitespace_only_source_pages_count": len(whitespace_only_page_ids),
                "chunk_count": total_chunks,
                "unique_chunk_id_count": len(seen_chunk_ids),
                "empty_chunks_count": empty_chunks_count,
                "whitespace_only_chunks_count": whitespace_only_chunks_count,
                "whitespace_only_chunk_ids": whitespace_only_chunk_ids,
            },
            "empty_source_page_ids": empty_source_page_ids,
            "whitespace_only_source_page_ids": whitespace_only_page_ids,
            "chunk_statistics": {
                "total_chunk_characters": sum(chunk_lengths),
                "total_chunk_words": total_words,
                "unique_source_character_coverage": total_unique_cov,
                "repeated_source_character_coverage": total_repeated_cov,
                "overlap_duplication_ratio": (
                    round(total_repeated_cov / total_unique_cov, 6) if total_unique_cov else 0.0
                ),
                "minimum_chunk_length": min(chunk_lengths) if chunk_lengths else 0,
                "maximum_chunk_length": max(chunk_lengths) if chunk_lengths else 0,
                "average_chunk_length": round(sum(chunk_lengths) / len(chunk_lengths), 2) if chunk_lengths else 0.0,
                "median_chunk_length": round(float(median(chunk_lengths)), 2) if chunk_lengths else 0.0,
                "short_final_chunks_count": short_final_chunks,
                "short_tail_multi_chunk_pages_count": short_tail_multi,
                "internal_boundary_count": total_internal_boundaries,
                "potential_sentence_boundary_splits": total_sentence_splits,
                "mid_word_boundary_splits": total_mid_word_splits,
                "semantic_boundary_reason_counts": dict(boundary_reason_counts),
                "actual_overlap_statistics": {
                    "adjacent_transition_count": len(adjacent_overlaps),
                    "nonzero_overlap_transition_count": sum(1 for v in adjacent_overlaps if v > 0),
                    "zero_overlap_transition_count": sum(1 for v in adjacent_overlaps if v == 0),
                    "target_overlap_characters": int(exec_cfg["maximum_overlap"]),
                    "minimum_actual_overlap": min(adjacent_overlaps) if adjacent_overlaps else 0,
                    "maximum_actual_overlap": max(adjacent_overlaps) if adjacent_overlaps else 0,
                    "average_actual_overlap": (
                        round(sum(adjacent_overlaps) / len(adjacent_overlaps), 2) if adjacent_overlaps else 0.0
                    ),
                    "median_actual_overlap": (
                        round(float(median(adjacent_overlaps)), 2) if adjacent_overlaps else 0.0
                    ),
                    "total_adjacent_overlap_characters": sum(adjacent_overlaps),
                },
            },
            "windowed_oversized_sentence_units": {
                "count": len(run_win_events),
                "events": run_win_events,
            },
            "memory_metrics": mem_now,
            "evidence_mapping_results": {
                "all_chunks_mapped_via_recover_original_span": True,
                "exact_direct_offset_count": evidence_counts[EVIDENCE_STATUS_EXACT_DIRECT],
                "exact_shifted_span_count": evidence_counts[EVIDENCE_STATUS_EXACT_SHIFTED],
                "conservative_covering_range_count": evidence_counts[EVIDENCE_STATUS_CONSERVATIVE_COVERING],
            },
            "inherited_warning_summary": {
                "pages_with_inherited_warnings_count": len(inherited_warning_page_ids),
                "inherited_warning_page_ids": sorted(inherited_warning_page_ids),
                "inherited_warnings_count": inherited_warnings_count,
            },
            "documents": doc_summaries,
            "outputs": {
                "chunks_jsonl": {
                    "relative_path": _safe_rel_posix(res_jsonl, workspace_resolved),
                    "size_bytes": jsonl_size_bytes,
                    "sha256": chunks_jsonl_sha,
                    "record_count": total_chunks,
                    "encoding": "utf-8",
                },
                "chunking_manifest_json": {
                    "relative_path": _safe_rel_posix(res_manifest, workspace_resolved),
                    "encoding": "utf-8",
                },
            },
            "readiness_status": CHUNKING_ARTIFACT_VERIFIED,
            "ready_for_downstream_embedding": True,
            "errors": [],
        }

        _atomic_write_json(manifest, res_manifest)
        manifest_sha = calculate_sha256(res_manifest, chunk_size=DEFAULT_CHUNK_SIZE)
        return {
            "configuration_id": exec_cfg["configuration_id"],
            "config_path": sem_cfg_res,
            "readiness_status": CHUNKING_ARTIFACT_VERIFIED,
            "chunks_jsonl_path": res_jsonl,
            "chunks_jsonl_sha256": chunks_jsonl_sha,
            "chunks_jsonl_size_bytes": jsonl_size_bytes,
            "chunking_manifest_path": res_manifest,
            "chunking_manifest_sha256": manifest_sha,
            "chunking_manifest_size_bytes": res_manifest.stat().st_size,
            "manifest": manifest,
        }
    except Exception:
        if tmp_jsonl_path is not None and tmp_jsonl_path.exists():
            try:
                tmp_jsonl_path.unlink()
            except OSError:
                pass
        if jsonl_published_fresh and not jsonl_preexisted and res_jsonl.exists():
            try:
                res_jsonl.unlink()
            except OSError:
                pass
        if not manifest_preexisted and res_manifest.exists():
            try:
                res_manifest.unlink()
            except OSError:
                pass
        raise


def verify_semantic_chunking_artifacts(
    chunks_jsonl_path: Path = Path("data/processed/chunks/semantic_1000_200_v2/chunks.jsonl"),
    chunking_manifest_path: Path = Path("data/processed/chunks/semantic_1000_200_v2/chunking_manifest.json"),
    *,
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
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Independently verify published SEMANTIC_1000_200_V2 corpus chunks and manifest."""
    errors: list[str] = []
    workspace_resolved = _resolve_workspace_root(workspace_root)
    res_jsonl = _resolve_inside_workspace(chunks_jsonl_path, workspace_resolved, label="Semantic chunks JSONL")
    res_manifest = _resolve_inside_workspace(chunking_manifest_path, workspace_resolved, label="Semantic manifest")
    sem_cfg_res = _resolve_inside_workspace(semantic_config_path, workspace_resolved, label="Semantic config")
    sem_cfg_raw, sem_file_sha = load_semantic_chunking_config(sem_cfg_res)
    exec_cfg = dict(sem_cfg_raw)
    exec_cfg["embedding_provider_status"] = EMBEDDING_PROVIDER_STATUS_CONFIGURED

    for lbl, p in (("Semantic chunks JSONL", res_jsonl), ("Semantic manifest", res_manifest)):
        if _is_link_or_reparse_point(p) or not p.is_file():
            errors.append(f"{lbl} missing or unsafe: {p.name}")
    if errors:
        return {"verified": False, "verification_status": CHUNKING_ARTIFACT_NOT_READY, "errors": errors}

    upstream = _verify_upstream_readiness(
        workspace_resolved=workspace_resolved,
        preprocessed_pages_path=preprocessed_pages_path,
        preprocessing_manifest_path=preprocessing_manifest_path,
        quality_report_path=quality_report_path,
        preprocessing_config_path=preprocessing_config_path,
        extracted_pages_path=extracted_pages_path,
        extraction_manifest_path=extraction_manifest_path,
        document_manifest_path=document_manifest_path,
        baseline_path=baseline_path,
        readiness_report_path=readiness_report_path,
    )
    manifest = json.loads(res_manifest.read_text(encoding="utf-8"))
    actual_jsonl_sha = calculate_sha256(res_jsonl, chunk_size=DEFAULT_CHUNK_SIZE)
    manifest_sha = calculate_sha256(res_manifest, chunk_size=DEFAULT_CHUNK_SIZE)

    if manifest.get("configuration_id") != exec_cfg["configuration_id"]:
        errors.append("Semantic manifest configuration_id mismatch.")
    if manifest.get("configuration_sha256") != exec_cfg["configuration_sha256"]:
        errors.append("Semantic manifest configuration_sha256 mismatch.")
    if manifest.get("chunking_config_file_sha256") != sem_file_sha:
        errors.append("Semantic manifest config file SHA-256 mismatch.")
    if manifest.get("inputs", {}).get("preprocessed_pages_sha256") != upstream["preprocessed_pages_sha256"]:
        errors.append("Semantic chunks are stale relative to preprocessed_pages.jsonl.")
    if manifest.get("outputs", {}).get("chunks_jsonl", {}).get("sha256") != actual_jsonl_sha:
        errors.append("chunks.jsonl SHA-256 disagrees with manifest.")
    if manifest.get("readiness_status") != CHUNKING_ARTIFACT_VERIFIED:
        errors.append("Semantic manifest does not declare CHUNKING_ARTIFACT_VERIFIED.")

    pages_by_id: dict[str, dict[str, Any]] = {}
    with upstream["resolved_preprocessed_pages"].open("r", encoding="utf-8") as pfh:
        for ln in pfh:
            s = ln.strip()
            if s:
                pr = json.loads(s)
                pages_by_id[pr["page_id"]] = pr

    chunks_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    with res_jsonl.open("r", encoding="utf-8") as cfh:
        for line_no, raw_ln in enumerate(cfh, start=1):
            s = raw_ln.strip()
            if not s:
                continue
            rec = json.loads(s)
            if rec.get("is_mock_embedding") is not False:
                errors.append(f"Mock semantic record forbidden at line {line_no}.")
            page_rec = pages_by_id.get(rec.get("page_id"))
            if page_rec is None:
                errors.append(f"Unknown page_id at line {line_no}.")
                continue
            rec_errs = validate_chunk_record(rec, expected_config=exec_cfg, page_record=page_rec)
            if rec_errs:
                errors.extend(rec_errs[:5])
                if len(errors) >= 20:
                    break
            cid = rec["chunk_id"]
            if cid in seen_ids:
                errors.append(f"Duplicate semantic chunk_id {cid!r}.")
            seen_ids.add(cid)
            chunks_by_page[rec["page_id"]].append(rec)

    for pid, page_rec in sorted(pages_by_id.items()):
        p_text = page_rec["cleaned_text"]
        p_chunks = chunks_by_page.get(pid, [])
        if p_text == "":
            if p_chunks:
                errors.append(f"Empty page {pid} emitted unexpected chunks.")
            continue
        intervals = [(int(c["cleaned_start_offset"]), int(c["cleaned_end_offset"])) for c in p_chunks]
        cov = compute_page_interval_coverage(intervals, len(p_text))
        if cov["uncovered_characters"] != 0:
            errors.append(f"Coverage gap on {pid}: {cov['uncovered_characters']} chars.")
        recon = reconstruct_page_from_chunks(p_chunks, p_text)
        if recon:
            errors.extend(recon[:5])

    pc = manifest.get("processed_counts", {})
    if pc.get("chunk_count") != len(seen_ids):
        errors.append("Manifest chunk_count disagrees with unique JSONL records.")

    verified = len(errors) == 0
    return {
        "configuration_id": exec_cfg["configuration_id"],
        "verified": verified,
        "verification_status": CHUNKING_ARTIFACT_VERIFIED if verified else CHUNKING_ARTIFACT_NOT_READY,
        "chunks_jsonl_sha256": actual_jsonl_sha,
        "chunking_manifest_sha256": manifest_sha,
        "verified_chunk_count": len(seen_ids),
        "verified_page_count": len(pages_by_id),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m app.chunking.semantic_pipeline",
        description="Execute or verify SEMANTIC_1000_200_V2 corpus chunking using CPU FastEmbed.",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--threads", type=int, default=DEFAULT_CPU_THREADS)
    args = parser.parse_args(argv)

    try:
        if args.verify_only:
            res = verify_semantic_chunking_artifacts()
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res["verified"] else 1

        provider = FastEmbedProvider(
            model_id=DEFAULT_FASTEMBED_MODEL_ID,
            cache_dir=DEFAULT_FASTEMBED_CACHE_DIR,
            cache_db_path=DEFAULT_EMBEDDING_CACHE_DB_PATH,
            threads=args.threads,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
            default_purpose=PURPOSE_SEMANTIC_SENTENCE,
            oversized_text_policy=OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
        )
        try:
            out = run_semantic_chunking_pipeline(provider, overwrite=args.overwrite)
        finally:
            provider.close()
        man = out["manifest"]
        print(
            json.dumps(
                {
                    "configuration_id": out["configuration_id"],
                    "readiness_status": out["readiness_status"],
                    "chunks_jsonl_sha256": out["chunks_jsonl_sha256"],
                    "chunking_manifest_sha256": out["chunking_manifest_sha256"],
                    "processed_counts": man["processed_counts"],
                    "chunk_statistics": man["chunk_statistics"],
                    "windowed_oversized_sentence_units": man["windowed_oversized_sentence_units"],
                    "memory_metrics": man["memory_metrics"],
                    "duration_seconds": man["processing_duration_seconds"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    except (ChunkingError, PathSecurityError, FileExistsError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "main",
    "run_semantic_chunking_pipeline",
    "verify_semantic_chunking_artifacts",
]

if __name__ == "__main__":
    raise SystemExit(main())
