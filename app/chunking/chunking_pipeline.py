"""Streaming M03-A corpus chunking pipeline, standalone verification, structural comparison, and CLI."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
from typing import Any

from app.chunking.chunk_contracts import (
    CANONICAL_RECURSIVE_SEPARATORS,
    CHUNKING_ARTIFACT_NOT_READY,
    CHUNKING_ARTIFACT_VERIFIED,
    CHUNKING_SCHEMA_VERSION,
    DEFAULT_APPROVED_CHUNKS_DIR,
    DEFAULT_APPROVED_REPORTS_DIR,
    DEFAULT_BASELINE_PATH,
    DEFAULT_CHUNKING_CONFIG_PATH,
    DEFAULT_COMPARISON_REPORT_PATH,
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
    STRATEGY_RECURSIVE,
    ChunkingConfigError,
    ChunkingError,
    ChunkingWriteError,
    load_and_validate_chunking_config,
    resolve_safe_chunking_output_paths,
    resolve_safe_comparison_report_path,
    sha256_text,
    validate_chunk_record,
)
from app.chunking.fixed_size_chunker import (
    chunk_preprocessed_page_record,
    compute_page_interval_coverage,
    count_boundary_splits,
    reconstruct_page_from_chunks,
)
from app.chunking.recursive_chunker import (
    chunk_preprocessed_page_recursively,
)
from app.ingestion.document_validator import (
    DEFAULT_CHUNK_SIZE,
    PathSecurityError,
    _atomic_write_json,
    _is_link_or_reparse_point,
    calculate_sha256,
    verify_against_frozen_baseline,
)
from app.preprocessing.pipeline_validator import (
    READINESS_STATUS_READY,
    _configure_utf8_streams,
    _resolve_inside_workspace,
    _resolve_workspace_root,
    _safe_rel_posix,
    _utc_now_iso,
)
from app.preprocessing.text_preprocessor import (
    verify_preprocessing_artifacts,
)


def _select_config(config_bundle: dict[str, Any], configuration_id: str) -> dict[str, Any]:
    by_id: dict[str, dict[str, Any]] = config_bundle["configurations_by_id"]
    if configuration_id not in by_id:
        raise ChunkingConfigError(
            f"Unknown configuration_id {configuration_id!r}; available: {sorted(by_id.keys())}."
        )
    return by_id[configuration_id]


def _verify_upstream_readiness(
    *,
    workspace_resolved: Path,
    preprocessed_pages_path: Path,
    preprocessing_manifest_path: Path,
    quality_report_path: Path,
    preprocessing_config_path: Path | None,
    extracted_pages_path: Path | None,
    extraction_manifest_path: Path | None,
    document_manifest_path: Path,
    baseline_path: Path | None,
    readiness_report_path: Path | None,
) -> dict[str, Any]:
    """Verify M02 readiness report (if supplied) and live M02-C upstream artifact integrity."""
    prep_ver = verify_preprocessing_artifacts(
        preprocessed_pages_path,
        preprocessing_manifest_path,
        quality_report_path,
        config_path=preprocessing_config_path,
        extracted_pages_path=extracted_pages_path,
        extraction_manifest_path=extraction_manifest_path,
        document_manifest_path=document_manifest_path,
        workspace_root=workspace_resolved,
    )
    if not prep_ver.get("verified", False):
        raise ChunkingError(
            "Upstream M02-C preprocessing artifact verification failed: "
            + "; ".join(prep_ver.get("errors", ["unknown error"]))
        )

    res_prep_pages = _resolve_inside_workspace(
        preprocessed_pages_path, workspace_resolved, label="Preprocessed pages JSONL"
    )
    res_prep_manifest = _resolve_inside_workspace(
        preprocessing_manifest_path, workspace_resolved, label="Preprocessing manifest"
    )
    res_qreport = _resolve_inside_workspace(
        quality_report_path, workspace_resolved, label="Text quality report"
    )
    res_doc_manifest = _resolve_inside_workspace(
        document_manifest_path, workspace_resolved, label="Document manifest"
    )

    prep_pages_sha = calculate_sha256(res_prep_pages, chunk_size=DEFAULT_CHUNK_SIZE)
    prep_manifest_sha = calculate_sha256(res_prep_manifest, chunk_size=DEFAULT_CHUNK_SIZE)
    qreport_sha = calculate_sha256(res_qreport, chunk_size=DEFAULT_CHUNK_SIZE)
    doc_manifest_sha = calculate_sha256(res_doc_manifest, chunk_size=DEFAULT_CHUNK_SIZE)

    prep_manifest = json.loads(res_prep_manifest.read_text(encoding="utf-8"))
    if not prep_manifest.get("ready_for_downstream_m03", False):
        raise ChunkingError("M02-C preprocessing_manifest.json reports ready_for_downstream_m03=false.")

    baseline_sha: str | None = None
    baseline_status: str | None = None
    if baseline_path is not None:
        res_baseline = _resolve_inside_workspace(
            baseline_path, workspace_resolved, label="Frozen corpus baseline"
        )
        if not res_baseline.is_file() or _is_link_or_reparse_point(res_baseline):
            raise ChunkingError("Frozen corpus baseline is missing or unsafe.")
        baseline_sha = calculate_sha256(res_baseline, chunk_size=DEFAULT_CHUNK_SIZE)
        doc_manifest = json.loads(res_doc_manifest.read_text(encoding="utf-8"))
        bv = verify_against_frozen_baseline(doc_manifest, res_baseline)
        baseline_status = bv.get("baseline_status")
        if not bv.get("benchmark_corpus_ready", False):
            raise ChunkingError(f"Frozen baseline check failed: {bv.get('errors')}")
        expected_base_in_prep = prep_manifest.get("inputs", {}).get("frozen_corpus_baseline_sha256")
        if expected_base_in_prep and expected_base_in_prep != baseline_sha:
            raise ChunkingError(
                "Frozen baseline SHA-256 disagrees with preprocessing_manifest inputs."
            )

    readiness_sha: str | None = None
    if readiness_report_path is not None:
        res_rr = _resolve_inside_workspace(
            readiness_report_path, workspace_resolved, label="M02 readiness report"
        )
        if not res_rr.is_file() or _is_link_or_reparse_point(res_rr):
            raise ChunkingError(f"M02 readiness report is missing or unsafe: {res_rr.name}")
        readiness_sha = calculate_sha256(res_rr, chunk_size=DEFAULT_CHUNK_SIZE)
        try:
            rr = json.loads(res_rr.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ChunkingError(f"Unable to parse M02 readiness report: {exc}") from exc
        if rr.get("readiness_status") != READINESS_STATUS_READY or rr.get("chunking_ready") is not True:
            raise ChunkingError(
                f"M02 readiness report blocks M03 chunking: readiness_status={rr.get('readiness_status')!r}, "
                f"chunking_ready={rr.get('chunking_ready')!r}."
            )
        contract = rr.get("m03_handoff_contract", {})
        if contract.get("approved_preprocessed_pages_sha256") != prep_pages_sha:
            raise ChunkingError(
                "preprocessed_pages.jsonl SHA-256 disagrees with M02 readiness report m03_handoff_contract."
            )
        if contract.get("approved_preprocessing_manifest_sha256") != prep_manifest_sha:
            raise ChunkingError(
                "preprocessing_manifest.json SHA-256 disagrees with M02 readiness report m03_handoff_contract."
            )

    return {
        "resolved_preprocessed_pages": res_prep_pages,
        "resolved_preprocessing_manifest": res_prep_manifest,
        "resolved_quality_report": res_qreport,
        "resolved_document_manifest": res_doc_manifest,
        "preprocessed_pages_sha256": prep_pages_sha,
        "preprocessing_manifest_sha256": prep_manifest_sha,
        "text_quality_report_sha256": qreport_sha,
        "document_manifest_sha256": doc_manifest_sha,
        "frozen_corpus_baseline_sha256": baseline_sha,
        "frozen_baseline_status": baseline_status,
        "m02_readiness_report_sha256": readiness_sha,
        "preprocessing_manifest": prep_manifest,
    }


def _default_output_paths_for_config(
    chunks_root_dir: Path,
    chunk_cfg: dict[str, Any],
) -> tuple[Path, Path]:
    subdir = chunks_root_dir / chunk_cfg["output_subdir"]
    return subdir / "chunks.jsonl", subdir / "chunking_manifest.json"


def run_chunking_configuration(
    configuration_id: str,
    *,
    config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
    preprocessed_pages_path: Path = DEFAULT_PREPROCESSED_PAGES_PATH,
    preprocessing_manifest_path: Path = DEFAULT_PREPROCESSING_MANIFEST_PATH,
    quality_report_path: Path = DEFAULT_QUALITY_REPORT_PATH,
    preprocessing_config_path: Path | None = DEFAULT_PREPROCESSING_CONFIG_PATH,
    extracted_pages_path: Path | None = DEFAULT_EXTRACTED_PAGES_PATH,
    extraction_manifest_path: Path | None = DEFAULT_EXTRACTION_MANIFEST_PATH,
    document_manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    baseline_path: Path | None = DEFAULT_BASELINE_PATH,
    readiness_report_path: Path | None = DEFAULT_DATA_READINESS_REPORT_PATH,
    chunks_jsonl_path: Path | None = None,
    chunking_manifest_path: Path | None = None,
    approved_chunks_dir: Path | None = None,
    raw_dir: Path | None = None,
    extracted_dir: Path | None = None,
    preprocessed_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream preprocessed pages under one validated configuration and publish verified M03-A artifacts."""
    t0 = time.perf_counter()
    workspace_resolved = _resolve_workspace_root(workspace_root)

    cfg_bundle, cfg_file_sha, res_cfg_path = load_and_validate_chunking_config(
        config_path, workspace_root=workspace_resolved
    )
    chunk_cfg = _select_config(cfg_bundle, configuration_id)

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
    default_jsonl, default_manifest = _default_output_paths_for_config(chunks_root, chunk_cfg)
    target_jsonl = default_jsonl if chunks_jsonl_path is None else Path(chunks_jsonl_path)
    target_manifest = default_manifest if chunking_manifest_path is None else Path(chunking_manifest_path)

    res_jsonl, res_manifest = resolve_safe_chunking_output_paths(
        target_jsonl,
        target_manifest,
        approved_chunks_dir=approved_chunks_dir,
        raw_dir=raw_dir,
        extracted_dir=extracted_dir,
        preprocessed_dir=preprocessed_dir,
        workspace_root=workspace_resolved,
        overwrite=overwrite,
    )

    jsonl_preexisted = res_jsonl.exists()
    manifest_preexisted = res_manifest.exists()
    res_jsonl.parent.mkdir(parents=True, exist_ok=True)
    res_manifest.parent.mkdir(parents=True, exist_ok=True)

    prep_manifest = upstream["preprocessing_manifest"]
    expected_doc_count = int(prep_manifest["expected_counts"]["document_count"])
    expected_page_count = int(prep_manifest["expected_counts"]["page_count"])
    prep_doc_meta = {d["document_id"]: d for d in prep_manifest.get("documents", [])}

    chunk_lengths: list[int] = []
    seen_chunk_ids: set[str] = set()
    seen_page_ids: set[str] = set()
    empty_source_page_ids: list[str] = []
    whitespace_only_source_page_ids: list[str] = []
    inherited_warning_page_ids: list[str] = []
    inherited_warnings_count = 0

    total_chunk_words = 0
    total_chunk_non_ws = 0
    total_unique_source_chars = 0
    total_repeated_source_chars = 0
    total_short_final_chunks = 0
    total_short_tail_multi_chunk_pages = 0
    total_empty_chunks = 0
    total_whitespace_chunks = 0
    total_potential_sentence_splits = 0
    total_mid_word_splits = 0
    total_internal_boundaries = 0
    evidence_status_counts: Counter[str] = Counter()

    is_recursive = chunk_cfg["strategy"] == STRATEGY_RECURSIVE
    adjacent_overlaps_all: list[int] = []
    rec_split_invocations: Counter[str] = Counter()
    rec_boundary_selected: Counter[str] = Counter()
    rec_leaf_units_total = 0

    per_doc_accum: dict[str, dict[str, Any]] = {}
    for did, pdoc in sorted(prep_doc_meta.items()):
        per_doc_accum[did] = {
            "document_id": did,
            "filename": pdoc["filename"],
            "relative_path": pdoc["relative_path"],
            "expected_page_count": int(pdoc["processed_page_count"]),
            "processed_page_count": 0,
            "chunked_page_count": 0,
            "empty_source_pages_count": 0,
            "whitespace_only_source_pages_count": 0,
            "chunk_count": 0,
            "source_cleaned_characters": 0,
            "total_chunk_characters": 0,
            "unique_covered_characters": 0,
            "repeated_characters": 0,
            "total_chunk_words": 0,
            "short_final_chunks_count": 0,
            "empty_chunks_count": 0,
            "whitespace_only_chunks_count": 0,
            "potential_sentence_boundary_splits": 0,
            "mid_word_boundary_splits": 0,
            "pages_with_inherited_warnings_count": 0,
            "inherited_warnings_count": 0,
            "evidence_mapping_counts": {
                EVIDENCE_STATUS_EXACT_DIRECT: 0,
                EVIDENCE_STATUS_EXACT_SHIFTED: 0,
                EVIDENCE_STATUS_CONSERVATIVE_COVERING: 0,
            },
            "lengths": [],
            "adjacent_overlaps": [],
            "rec_boundary_selected": Counter(),
            "rec_split_invocations": Counter(),
        }

    tmp_jsonl_path: Path | None = None
    jsonl_published_fresh = False
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{res_jsonl.stem}_",
            suffix=".jsonl.tmp",
            dir=str(res_jsonl.parent),
        )
        tmp_jsonl_path = Path(tmp_name)
        os.close(fd)

        hasher = hashlib.sha256()
        with (
            upstream["resolved_preprocessed_pages"].open("r", encoding="utf-8") as src_fh,
            tmp_jsonl_path.open("w", encoding="utf-8", newline="\n") as out_fh,
        ):
            for raw_line in src_fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                page_rec = json.loads(stripped)
                did = page_rec["document_id"]
                pid = page_rec["page_id"]
                if pid in seen_page_ids:
                    raise ChunkingError(f"Duplicate preprocessed page_id encountered: {pid!r}.")
                seen_page_ids.add(pid)
                if did not in per_doc_accum:
                    raise ChunkingError(
                        f"Preprocessed page '{pid}' references unknown document_id '{did}'."
                    )

                if is_recursive:
                    page_chunks, diag = chunk_preprocessed_page_recursively(
                        page_rec,
                        chunk_cfg,
                        chunk_config_file_sha256=cfg_file_sha,
                        schema_version=cfg_bundle["chunking_schema_version"],
                        config_version=cfg_bundle["chunking_config_version"],
                    )
                else:
                    page_chunks, diag = chunk_preprocessed_page_record(
                        page_rec,
                        chunk_cfg,
                        chunk_config_file_sha256=cfg_file_sha,
                        schema_version=cfg_bundle["chunking_schema_version"],
                        config_version=cfg_bundle["chunking_config_version"],
                    )

                recon_errors = reconstruct_page_from_chunks(page_chunks, page_rec["cleaned_text"])
                if recon_errors:
                    raise ChunkingError("; ".join(recon_errors))

                d_acc = per_doc_accum[did]
                d_acc["processed_page_count"] += 1
                if len(page_chunks) > 1:
                    prev_p_end = int(page_chunks[0]["cleaned_end_offset"])
                    for pc_rec in page_chunks[1:]:
                        adj_ov = max(0, prev_p_end - int(pc_rec["cleaned_start_offset"]))
                        adjacent_overlaps_all.append(adj_ov)
                        d_acc["adjacent_overlaps"].append(adj_ov)
                        prev_p_end = int(pc_rec["cleaned_end_offset"])

                rec_tel = diag.get("recursive_telemetry")
                if rec_tel:
                    rec_leaf_units_total += int(rec_tel["leaf_units_produced"])
                    for k, v in rec_tel["separator_split_invocations"].items():
                        rec_split_invocations[k] += int(v)
                        d_acc["rec_split_invocations"][k] += int(v)
                    for k, v in rec_tel["boundary_level_selected_counts"].items():
                        rec_boundary_selected[k] += int(v)
                        d_acc["rec_boundary_selected"][k] += int(v)
                cov = diag["coverage"]
                d_acc["source_cleaned_characters"] += cov["source_characters"]
                d_acc["unique_covered_characters"] += cov["unique_covered_characters"]
                d_acc["repeated_characters"] += cov["repeated_characters"]
                total_unique_source_chars += cov["unique_covered_characters"]
                total_repeated_source_chars += cov["repeated_characters"]

                splits = diag["boundary_splits"]
                d_acc["potential_sentence_boundary_splits"] += splits["potential_sentence_boundary_splits"]
                d_acc["mid_word_boundary_splits"] += splits["mid_word_boundary_splits"]
                total_potential_sentence_splits += splits["potential_sentence_boundary_splits"]
                total_mid_word_splits += splits["mid_word_boundary_splits"]
                total_internal_boundaries += splits["internal_boundary_count"]

                if diag["is_empty_source_page"]:
                    d_acc["empty_source_pages_count"] += 1
                    empty_source_page_ids.append(pid)
                else:
                    d_acc["chunked_page_count"] += 1
                    if diag["is_whitespace_only_source_page"]:
                        d_acc["whitespace_only_source_pages_count"] += 1
                        whitespace_only_source_page_ids.append(pid)

                p_warnings = diag["quality_warnings"]
                if p_warnings:
                    inherited_warning_page_ids.append(pid)
                    inherited_warnings_count += len(p_warnings)
                    d_acc["pages_with_inherited_warnings_count"] += 1
                    d_acc["inherited_warnings_count"] += len(p_warnings)

                if page_chunks:
                    last_len = page_chunks[-1]["character_count"]
                    if last_len < chunk_cfg["chunk_size"]:
                        total_short_final_chunks += 1
                        d_acc["short_final_chunks_count"] += 1
                        if len(page_chunks) > 1:
                            total_short_tail_multi_chunk_pages += 1

                for chunk in page_chunks:
                    cid = chunk["chunk_id"]
                    if cid in seen_chunk_ids:
                        raise ChunkingError(f"Duplicate chunk_id generated: {cid!r}.")
                    seen_chunk_ids.add(cid)

                    c_len = int(chunk["character_count"])
                    c_words = int(chunk["word_count"])
                    c_non_ws = int(chunk["non_whitespace_character_count"])
                    map_status = chunk["evidence_mapping_status"]

                    chunk_lengths.append(c_len)
                    total_chunk_words += c_words
                    total_chunk_non_ws += c_non_ws
                    evidence_status_counts[map_status] += 1

                    d_acc["chunk_count"] += 1
                    d_acc["total_chunk_characters"] += c_len
                    d_acc["total_chunk_words"] += c_words
                    d_acc["lengths"].append(c_len)
                    d_acc["evidence_mapping_counts"][map_status] += 1

                    if c_len == 0:
                        total_empty_chunks += 1
                        d_acc["empty_chunks_count"] += 1
                    elif chunk["is_empty_or_whitespace"]:
                        total_whitespace_chunks += 1
                        d_acc["whitespace_only_chunks_count"] += 1

                    encoded_line = (json.dumps(chunk, ensure_ascii=False) + "\n").encode("utf-8")
                    hasher.update(encoded_line)
                    out_fh.write(encoded_line.decode("utf-8"))

            out_fh.flush()
            os.fsync(out_fh.fileno())

        if len(seen_page_ids) != expected_page_count:
            raise ChunkingError(
                f"Processed {len(seen_page_ids)} pages, expected {expected_page_count}."
            )

        jsonl_size_bytes = tmp_jsonl_path.stat().st_size
        chunks_jsonl_sha = hasher.hexdigest()
        os.replace(tmp_jsonl_path, res_jsonl)
        tmp_jsonl_path = None
        if not jsonl_preexisted:
            jsonl_published_fresh = True

        total_elapsed = round(time.perf_counter() - t0, 6)
        total_chunks = len(chunk_lengths)
        total_chunk_chars = sum(chunk_lengths)
        min_len = min(chunk_lengths) if chunk_lengths else 0
        max_len = max(chunk_lengths) if chunk_lengths else 0
        avg_len = round(total_chunk_chars / total_chunks, 2) if total_chunks else 0.0
        med_len = round(float(median(chunk_lengths)), 2) if chunk_lengths else 0.0
        dup_ratio = (
            round(total_repeated_source_chars / total_unique_source_chars, 6)
            if total_unique_source_chars > 0
            else 0.0
        )
        dup_share_total = (
            round(total_repeated_source_chars / total_chunk_chars, 6)
            if total_chunk_chars > 0
            else 0.0
        )

        doc_summaries: list[dict[str, Any]] = []
        for did in sorted(per_doc_accum.keys()):
            da = per_doc_accum[did]
            lens = da.pop("lengths")
            d_ovs = da.pop("adjacent_overlaps")
            d_bsel = da.pop("rec_boundary_selected")
            d_sinv = da.pop("rec_split_invocations")
            d_chunks = da["chunk_count"]
            d_chars = da["total_chunk_characters"]
            d_unique = da["unique_covered_characters"]
            d_rep = da["repeated_characters"]
            da["minimum_chunk_length"] = min(lens) if lens else 0
            da["maximum_chunk_length"] = max(lens) if lens else 0
            da["average_chunk_length"] = round(d_chars / d_chunks, 2) if d_chunks else 0.0
            da["median_chunk_length"] = round(float(median(lens)), 2) if lens else 0.0
            da["coverage_ratio"] = (
                round(d_unique / da["source_cleaned_characters"], 6)
                if da["source_cleaned_characters"] > 0
                else 1.0
            )
            da["overlap_duplication_ratio"] = (
                round(d_rep / d_unique, 6) if d_unique > 0 else 0.0
            )
            da["actual_adjacent_overlap_stats"] = {
                "transition_count": len(d_ovs),
                "minimum": min(d_ovs) if d_ovs else 0,
                "maximum": max(d_ovs) if d_ovs else 0,
                "average": round(sum(d_ovs) / len(d_ovs), 2) if d_ovs else 0.0,
                "median": round(float(median(d_ovs)), 2) if d_ovs else 0.0,
            }
            if is_recursive:
                da["recursive_boundary_counts"] = {
                    "separator_split_invocations": {
                        k: d_sinv.get(k, 0) for k in CANONICAL_RECURSIVE_SEPARATORS
                    },
                    "chunk_ending_boundary_counts": {
                        **{k: d_bsel.get(k, 0) for k in CANONICAL_RECURSIVE_SEPARATORS},
                        "page_end": d_bsel.get("page_end", 0),
                    },
                    "character_fallback_count": d_sinv.get("character_fallback", 0),
                }
            doc_summaries.append(da)

        ov_target = int(chunk_cfg["chunk_overlap"])
        actual_ov_summary = {
            "adjacent_transition_count": len(adjacent_overlaps_all),
            "nonzero_overlap_transition_count": sum(1 for v in adjacent_overlaps_all if v > 0),
            "zero_overlap_transition_count": sum(1 for v in adjacent_overlaps_all if v == 0),
            "target_overlap_characters": ov_target,
            "minimum_actual_overlap": min(adjacent_overlaps_all) if adjacent_overlaps_all else 0,
            "maximum_actual_overlap": max(adjacent_overlaps_all) if adjacent_overlaps_all else 0,
            "average_actual_overlap": (
                round(sum(adjacent_overlaps_all) / len(adjacent_overlaps_all), 2)
                if adjacent_overlaps_all
                else 0.0
            ),
            "median_actual_overlap": (
                round(float(median(adjacent_overlaps_all)), 2)
                if adjacent_overlaps_all
                else 0.0
            ),
            "total_adjacent_overlap_characters": sum(adjacent_overlaps_all),
        }

        manifest: dict[str, Any] = {
            "chunking_schema_version": cfg_bundle["chunking_schema_version"],
            "chunking_config_version": cfg_bundle["chunking_config_version"],
            "configuration_id": chunk_cfg["configuration_id"],
            "configuration_sha256": chunk_cfg["configuration_sha256"],
            "chunking_config_relative_path": _safe_rel_posix(res_cfg_path, workspace_resolved),
            "chunking_config_file_sha256": cfg_file_sha,
            "configuration": {
                "configuration_id": chunk_cfg["configuration_id"],
                "strategy": chunk_cfg["strategy"],
                "chunk_size": chunk_cfg["chunk_size"],
                "chunk_overlap": chunk_cfg["chunk_overlap"],
                "step_size": chunk_cfg["step_size"],
                **(
                    {
                        "overlap_policy": chunk_cfg["overlap_policy"],
                        "separator_hierarchy": [
                            s["name"] if isinstance(s, dict) else s
                            for s in chunk_cfg["separator_hierarchy"]
                        ],
                    }
                    if is_recursive
                    else {}
                ),
                "measurement_unit": chunk_cfg["measurement_unit"],
                "cross_page_chunking": chunk_cfg["cross_page_chunking"],
                "experimental_status": chunk_cfg.get(
                    "experimental_status", "initial_experimental_configuration_not_optimized"
                ),
            },
            "generated_at_utc": _utc_now_iso(),
            "processing_duration_seconds": total_elapsed,
            "inputs": {
                "frozen_corpus_baseline_sha256": upstream["frozen_corpus_baseline_sha256"],
                "frozen_baseline_status": upstream["frozen_baseline_status"],
                "m02_readiness_report_sha256": upstream["m02_readiness_report_sha256"],
                "document_manifest_relative_path": _safe_rel_posix(
                    upstream["resolved_document_manifest"], workspace_resolved
                ),
                "document_manifest_sha256": upstream["document_manifest_sha256"],
                "preprocessing_manifest_relative_path": _safe_rel_posix(
                    upstream["resolved_preprocessing_manifest"], workspace_resolved
                ),
                "preprocessing_manifest_sha256": upstream["preprocessing_manifest_sha256"],
                "preprocessed_pages_relative_path": _safe_rel_posix(
                    upstream["resolved_preprocessed_pages"], workspace_resolved
                ),
                "preprocessed_pages_sha256": upstream["preprocessed_pages_sha256"],
                "text_quality_report_relative_path": _safe_rel_posix(
                    upstream["resolved_quality_report"], workspace_resolved
                ),
                "text_quality_report_sha256": upstream["text_quality_report_sha256"],
            },
            "expected_counts": {
                "document_count": expected_doc_count,
                "page_count": expected_page_count,
            },
            "processed_counts": {
                "document_count": len(doc_summaries),
                "page_count": len(seen_page_ids),
                "chunked_page_count": len(seen_page_ids) - len(empty_source_page_ids),
                "empty_source_pages_count": len(empty_source_page_ids),
                "whitespace_only_source_pages_count": len(whitespace_only_source_page_ids),
                "chunk_count": total_chunks,
                "unique_chunk_id_count": len(seen_chunk_ids),
                "empty_chunks_count": total_empty_chunks,
                "whitespace_only_chunks_count": total_whitespace_chunks,
            },
            "empty_source_page_ids": sorted(empty_source_page_ids),
            "whitespace_only_source_page_ids": sorted(whitespace_only_source_page_ids),
            "chunk_statistics": {
                "total_chunk_characters": total_chunk_chars,
                "total_non_whitespace_chunk_characters": total_chunk_non_ws,
                "total_chunk_words": total_chunk_words,
                "minimum_chunk_length": min_len,
                "maximum_chunk_length": max_len,
                "average_chunk_length": avg_len,
                "median_chunk_length": med_len,
                "short_final_chunks_count": total_short_final_chunks,
                "short_tail_multi_chunk_pages_count": total_short_tail_multi_chunk_pages,
                "unique_source_character_coverage": total_unique_source_chars,
                "repeated_source_character_coverage": total_repeated_source_chars,
                "source_character_coverage_ratio": (
                    round(total_unique_source_chars / int(prep_manifest["before_after_statistics"]["cleaned_character_count"]), 6)
                    if int(prep_manifest["before_after_statistics"]["cleaned_character_count"]) > 0
                    else 1.0
                ),
                "overlap_duplication_ratio": dup_ratio,
                "repeated_share_of_total_chunk_chars": dup_share_total,
                "duplication_ratio_denominators": {
                    "overlap_duplication_ratio": "repeated_source_character_coverage / unique_source_character_coverage",
                    "repeated_share_of_total_chunk_chars": "repeated_source_character_coverage / total_chunk_characters",
                },
                "actual_overlap_statistics": actual_ov_summary,
                "internal_boundary_count": total_internal_boundaries,
                "potential_sentence_boundary_splits": total_potential_sentence_splits,
                "mid_word_boundary_splits": total_mid_word_splits,
            },
            **(
                {
                    "recursive_boundary_analysis": {
                        "total_leaf_units_produced": rec_leaf_units_total,
                        "separator_split_invocations": {
                            k: rec_split_invocations.get(k, 0) for k in CANONICAL_RECURSIVE_SEPARATORS
                        },
                        "chunk_ending_boundary_counts": {
                            **{k: rec_boundary_selected.get(k, 0) for k in CANONICAL_RECURSIVE_SEPARATORS},
                            "page_end": rec_boundary_selected.get("page_end", 0),
                        },
                        "character_fallback_count": rec_split_invocations.get("character_fallback", 0),
                    }
                }
                if is_recursive
                else {}
            ),
            "evidence_mapping_results": {
                "all_chunks_mapped_via_recover_original_span": total_chunks > 0 or len(seen_page_ids) == len(empty_source_page_ids),
                "exact_direct_offset_count": evidence_status_counts[EVIDENCE_STATUS_EXACT_DIRECT],
                "exact_shifted_span_count": evidence_status_counts[EVIDENCE_STATUS_EXACT_SHIFTED],
                "conservative_covering_range_count": evidence_status_counts[EVIDENCE_STATUS_CONSERVATIVE_COVERING],
                "mapping_note": (
                    "Chunks classified as CONSERVATIVE_COVERING_RANGE touch upstream transformed or removed segments; "
                    "recover_original_span() returns the minimal covering original extracted range rather than "
                    "assuming identical character offsets."
                ),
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
            "limitations": [
                "Character lengths measured in Unicode code points; NOT LLM tokenizer token counts.",
                "Configurations are unoptimized experimental baselines intended for downstream comparison only.",
                "Chunking strictly respects 1-based physical PDF page boundaries; cross-page continuity is excluded.",
                "Structural sentence-boundary and mid-word split counts do not predict retrieval quality.",
            ]
            + (
                [
                    "Sentence splitting uses deterministic regex/abbreviation heuristics and may miss uncommon abbreviations, mathematical expressions, or citation formats.",
                    "Recursive chunking follows syntactic text boundaries rather than embedding semantic similarity.",
                ]
                if is_recursive
                else []
            ),
        }

        _atomic_write_json(manifest, res_manifest)
        manifest_sha = calculate_sha256(res_manifest, chunk_size=DEFAULT_CHUNK_SIZE)
        manifest_size = res_manifest.stat().st_size

        return {
            "configuration_id": chunk_cfg["configuration_id"],
            "config_path": res_cfg_path,
            "readiness_status": CHUNKING_ARTIFACT_VERIFIED,
            "chunks_jsonl_path": res_jsonl,
            "chunks_jsonl_sha256": chunks_jsonl_sha,
            "chunks_jsonl_size_bytes": jsonl_size_bytes,
            "chunking_manifest_path": res_manifest,
            "chunking_manifest_sha256": manifest_sha,
            "chunking_manifest_size_bytes": manifest_size,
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


def verify_chunking_artifacts(
    configuration_id: str,
    chunks_jsonl_path: Path,
    chunking_manifest_path: Path,
    *,
    config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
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
    """Independently verify integrity, freshness, coverage, offsets, and counts of M03-A artifacts."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        workspace_resolved = _resolve_workspace_root(workspace_root)
        res_jsonl = _resolve_inside_workspace(chunks_jsonl_path, workspace_resolved, label="Chunks JSONL")
        res_manifest = _resolve_inside_workspace(
            chunking_manifest_path, workspace_resolved, label="Chunking manifest"
        )
        cfg_bundle, cfg_file_sha, _ = load_and_validate_chunking_config(
            config_path, workspace_root=workspace_resolved
        )
        chunk_cfg = _select_config(cfg_bundle, configuration_id)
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
    except (PathSecurityError, ChunkingError, ValueError, OSError) as exc:
        return {
            "configuration_id": configuration_id,
            "verification_status": CHUNKING_ARTIFACT_NOT_READY,
            "verified": False,
            "chunks_jsonl_sha256": None,
            "chunking_manifest_sha256": None,
            "errors": [str(exc)],
            "warnings": [],
        }

    for lbl, fpath in (("Chunks JSONL", res_jsonl), ("Chunking manifest", res_manifest)):
        if _is_link_or_reparse_point(fpath) or not fpath.is_file():
            errors.append(f"{lbl} is missing or not a regular file: {fpath.name}")

    if errors:
        return {
            "configuration_id": configuration_id,
            "verification_status": CHUNKING_ARTIFACT_NOT_READY,
            "verified": False,
            "chunks_jsonl_sha256": None,
            "chunking_manifest_sha256": None,
            "errors": errors,
            "warnings": warnings,
        }

    try:
        manifest = json.loads(res_manifest.read_text(encoding="utf-8"))
        manifest_sha = calculate_sha256(res_manifest, chunk_size=DEFAULT_CHUNK_SIZE)
        actual_jsonl_sha = calculate_sha256(res_jsonl, chunk_size=DEFAULT_CHUNK_SIZE)
        actual_jsonl_size = res_jsonl.stat().st_size
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {
            "configuration_id": configuration_id,
            "verification_status": CHUNKING_ARTIFACT_NOT_READY,
            "verified": False,
            "chunks_jsonl_sha256": None,
            "chunking_manifest_sha256": None,
            "errors": [f"Unable to read chunking artifacts: {exc}"],
            "warnings": warnings,
        }

    if manifest.get("chunking_schema_version") != CHUNKING_SCHEMA_VERSION:
        errors.append("Chunking manifest schema_version mismatch.")
    if manifest.get("configuration_id") != configuration_id:
        errors.append("Chunking manifest configuration_id mismatch.")
    if manifest.get("configuration_sha256") != chunk_cfg["configuration_sha256"]:
        errors.append("Chunking manifest configuration_sha256 mismatch (config parameters changed).")
    if manifest.get("chunking_config_file_sha256") != cfg_file_sha:
        errors.append("chunking_config_file_sha256 disagrees with live chunking_config.json.")
    if manifest.get("readiness_status") != CHUNKING_ARTIFACT_VERIFIED or manifest.get("ready_for_downstream_embedding") is not True:
        errors.append("Chunking manifest does not declare CHUNKING_ARTIFACT_VERIFIED readiness.")

    m_inputs = manifest.get("inputs", {})
    if m_inputs.get("preprocessed_pages_sha256") != upstream["preprocessed_pages_sha256"]:
        errors.append("preprocessed_pages.jsonl SHA-256 mismatch (chunk artifacts are stale).")
    if m_inputs.get("preprocessing_manifest_sha256") != upstream["preprocessing_manifest_sha256"]:
        errors.append("preprocessing_manifest.json SHA-256 mismatch (chunk artifacts are stale).")
    if m_inputs.get("text_quality_report_sha256") != upstream["text_quality_report_sha256"]:
        errors.append("text_quality_report.json SHA-256 mismatch (chunk artifacts are stale).")
    if upstream["frozen_corpus_baseline_sha256"] and m_inputs.get("frozen_corpus_baseline_sha256") != upstream["frozen_corpus_baseline_sha256"]:
        errors.append("frozen_corpus_baseline.json SHA-256 mismatch.")

    m_jsonl_out = manifest.get("outputs", {}).get("chunks_jsonl", {})
    if m_jsonl_out.get("sha256") != actual_jsonl_sha:
        errors.append("chunks.jsonl SHA-256 on disk does not match chunking_manifest.json.")
    if m_jsonl_out.get("size_bytes") != actual_jsonl_size:
        errors.append("chunks.jsonl size_bytes disagrees with chunking_manifest.json.")

    pages_by_id: dict[str, dict[str, Any]] = {}
    with upstream["resolved_preprocessed_pages"].open("r", encoding="utf-8") as pfh:
        for ln in pfh:
            s = ln.strip()
            if s:
                pr = json.loads(s)
                pages_by_id[pr["page_id"]] = pr

    chunks_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_chunk_ids: set[str] = set()
    chunk_lengths: list[int] = []
    evidence_counts: Counter[str] = Counter()
    doc_chunk_counts: Counter[str] = Counter()
    empty_chunks = 0
    ws_chunks = 0
    total_words = 0

    try:
        with res_jsonl.open("r", encoding="utf-8") as cfh:
            for line_no, raw_ln in enumerate(cfh, start=1):
                s = raw_ln.strip()
                if not s:
                    errors.append(f"Blank line in chunks.jsonl at line {line_no}.")
                    continue
                rec = json.loads(s)
                pid = rec.get("page_id")
                page_rec = pages_by_id.get(pid)
                if page_rec is None:
                    errors.append(f"Chunk at line {line_no} references unknown page_id {pid!r}.")
                    continue
                rec_errors = validate_chunk_record(
                    rec,
                    expected_config=chunk_cfg,
                    page_record=page_rec,
                )
                if rec_errors:
                    errors.extend(rec_errors[:5])
                    if len(errors) >= 25:
                        break
                cid = rec["chunk_id"]
                if cid in seen_chunk_ids:
                    errors.append(f"Duplicate chunk_id detected in chunks.jsonl: {cid!r}.")
                seen_chunk_ids.add(cid)
                chunks_by_page[pid].append(rec)
                c_len = int(rec["character_count"])
                chunk_lengths.append(c_len)
                evidence_counts[rec["evidence_mapping_status"]] += 1
                doc_chunk_counts[rec["document_id"]] += 1
                total_words += int(rec["word_count"])
                if c_len == 0:
                    empty_chunks += 1
                elif rec["is_empty_or_whitespace"]:
                    ws_chunks += 1
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        errors.append(f"Corrupted chunks.jsonl ({type(exc).__name__}): {exc}")

    # Verify per-page coverage, warning propagation, adjacent overlap bounds, and full page reconstruction!
    total_unique = 0
    total_repeated = 0
    actual_empty_pages: list[str] = []
    actual_warning_pages: list[str] = []
    verified_adjacent_overlaps: list[int] = []
    max_ov_allowed = int(chunk_cfg["chunk_overlap"])
    is_rec_cfg = chunk_cfg["strategy"] == STRATEGY_RECURSIVE

    for pid, page_rec in sorted(pages_by_id.items()):
        p_text = page_rec["cleaned_text"]
        p_len = len(p_text)
        p_chunks = chunks_by_page.get(pid, [])
        if p_len == 0:
            actual_empty_pages.append(pid)
            if p_chunks:
                errors.append(f"Empty page {pid} should not produce non-empty chunks.")
        else:
            intervals = [
                (int(c["cleaned_start_offset"]), int(c["cleaned_end_offset"]))
                for c in p_chunks
            ]
            cov = compute_page_interval_coverage(intervals, p_len)
            total_unique += cov["unique_covered_characters"]
            total_repeated += cov["repeated_characters"]
            if cov["uncovered_characters"] != 0:
                errors.append(
                    f"Incomplete page coverage on {pid}: {cov['uncovered_characters']} uncovered char(s)."
                )
            recon_err = reconstruct_page_from_chunks(p_chunks, p_text)
            if recon_err:
                errors.extend(recon_err[:5])
            if len(p_chunks) > 1:
                ordered_pc = sorted(p_chunks, key=lambda c: int(c["chunk_index_within_page"]))
                prev_e = int(ordered_pc[0]["cleaned_end_offset"])
                for pc_item in ordered_pc[1:]:
                    cur_s = int(pc_item["cleaned_start_offset"])
                    adj_ov = max(0, prev_e - cur_s)
                    verified_adjacent_overlaps.append(adj_ov)
                    if is_rec_cfg and adj_ov > max_ov_allowed:
                        errors.append(
                            f"Recursive overlap {adj_ov} exceeded chunk_overlap={max_ov_allowed} on {pid}."
                        )
                    prev_e = int(pc_item["cleaned_end_offset"])

        if page_rec.get("quality_warnings"):
            actual_warning_pages.append(pid)
            if p_len > 0 and not p_chunks:
                errors.append(f"Nonempty warning page {pid} missing chunks.")

    # Reconcile manifest stats with streamed JSONL totals
    pc = manifest.get("processed_counts", {})
    cs_stats = manifest.get("chunk_statistics", {})
    if pc.get("chunk_count") != len(chunk_lengths):
        errors.append(
            f"Manifest chunk_count ({pc.get('chunk_count')}) disagrees with JSONL records ({len(chunk_lengths)})."
        )
    if pc.get("unique_chunk_id_count") != len(seen_chunk_ids):
        errors.append("Manifest unique_chunk_id_count disagrees with actual unique IDs.")
    if pc.get("empty_source_pages_count") != len(actual_empty_pages):
        errors.append("Manifest empty_source_pages_count mismatch.")
    if sorted(manifest.get("empty_source_page_ids", [])) != sorted(actual_empty_pages):
        errors.append("Manifest empty_source_page_ids mismatch.")
    if sorted(manifest.get("inherited_warning_summary", {}).get("inherited_warning_page_ids", [])) != sorted(actual_warning_pages):
        errors.append("Manifest inherited_warning_page_ids disagrees with preprocessed pages.")
    if cs_stats.get("total_chunk_characters") != sum(chunk_lengths):
        errors.append("Manifest total_chunk_characters disagrees with streamed sum.")
    if cs_stats.get("total_chunk_words") != total_words:
        errors.append("Manifest total_chunk_words disagrees with streamed sum.")
    if cs_stats.get("unique_source_character_coverage") != total_unique:
        errors.append("Manifest unique_source_character_coverage disagrees with interval union.")
    if cs_stats.get("repeated_source_character_coverage") != total_repeated:
        errors.append("Manifest repeated_source_character_coverage disagrees with page intervals.")
    expected_min = min(chunk_lengths) if chunk_lengths else 0
    expected_max = max(chunk_lengths) if chunk_lengths else 0
    expected_avg = round(sum(chunk_lengths) / len(chunk_lengths), 2) if chunk_lengths else 0.0
    expected_med = round(float(median(chunk_lengths)), 2) if chunk_lengths else 0.0
    if expected_max > int(chunk_cfg["chunk_size"]):
        errors.append(
            f"Oversized chunk detected: maximum length {expected_max} exceeds chunk_size={chunk_cfg['chunk_size']}."
        )
    if cs_stats.get("minimum_chunk_length") != expected_min:
        errors.append("Manifest minimum_chunk_length disagrees with chunks.")
    if cs_stats.get("maximum_chunk_length") != expected_max:
        errors.append("Manifest maximum_chunk_length disagrees with chunks.")
    if cs_stats.get("average_chunk_length") != expected_avg:
        errors.append("Manifest average_chunk_length disagrees with chunks.")
    if cs_stats.get("median_chunk_length") != expected_med:
        errors.append("Manifest median_chunk_length disagrees with chunks.")
    if pc.get("empty_chunks_count") != empty_chunks or pc.get("whitespace_only_chunks_count") != ws_chunks:
        errors.append("Manifest empty/whitespace chunk counts disagree with JSONL records.")
    if m_jsonl_out.get("record_count") != len(chunk_lengths):
        errors.append("Manifest outputs.chunks_jsonl.record_count disagrees with JSONL records.")

    for doc_entry in manifest.get("documents", []):
        did = doc_entry.get("document_id")
        if doc_chunk_counts[did] != doc_entry.get("chunk_count"):
            errors.append(f"Per-document chunk_count mismatch for '{did}'.")

    verified = len(errors) == 0
    return {
        "configuration_id": configuration_id,
        "verification_status": CHUNKING_ARTIFACT_VERIFIED if verified else CHUNKING_ARTIFACT_NOT_READY,
        "verified": verified,
        "chunks_jsonl_sha256": actual_jsonl_sha,
        "chunking_manifest_sha256": manifest_sha,
        "chunks_jsonl_size_bytes": actual_jsonl_size,
        "verified_chunk_count": len(chunk_lengths),
        "unique_chunk_ids": len(seen_chunk_ids),
        "verified_page_count": len(pages_by_id),
        "evidence_mapping_counts": dict(evidence_counts),
        "actual_overlap_statistics": {
            "adjacent_transition_count": len(verified_adjacent_overlaps),
            "nonzero_overlap_transition_count": sum(1 for v in verified_adjacent_overlaps if v > 0),
            "zero_overlap_transition_count": sum(1 for v in verified_adjacent_overlaps if v == 0),
            "target_overlap_characters": max_ov_allowed,
            "minimum_actual_overlap": min(verified_adjacent_overlaps) if verified_adjacent_overlaps else 0,
            "maximum_actual_overlap": max(verified_adjacent_overlaps) if verified_adjacent_overlaps else 0,
            "average_actual_overlap": (
                round(sum(verified_adjacent_overlaps) / len(verified_adjacent_overlaps), 2)
                if verified_adjacent_overlaps
                else 0.0
            ),
            "median_actual_overlap": (
                round(float(median(verified_adjacent_overlaps)), 2)
                if verified_adjacent_overlaps
                else 0.0
            ),
            "total_adjacent_overlap_characters": sum(verified_adjacent_overlaps),
        },
        "errors": errors,
        "warnings": warnings,
    }


def _collect_representative_examples(
    *,
    preprocessed_pages_path: Path,
    chunks_paths_by_id: dict[str, Path],
    target_page_id: str = "doc_1706_03762v7_ef0e5369_p0001",
) -> dict[str, Any]:
    """Collect compact boundary-overlap examples across all compared strategies."""
    pages_by_pid: dict[str, dict[str, Any]] = {}
    with preprocessed_pages_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if s:
                pr = json.loads(s)
                pages_by_pid[pr["page_id"]] = pr

    def _group_by_pid(path: Path) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if s:
                    rec = json.loads(s)
                    grouped[rec["page_id"]].append(rec)
        return grouped

    grouped_by_cfg = {cid: _group_by_pid(path) for cid, path in chunks_paths_by_id.items()}

    chosen_pid: str | None = None
    if all(len(grouped_by_cfg[cid].get(target_page_id, [])) >= 2 for cid in grouped_by_cfg):
        chosen_pid = target_page_id
    else:
        for pid in sorted(pages_by_pid.keys()):
            if all(len(grouped_by_cfg[cid].get(pid, [])) >= 2 for cid in grouped_by_cfg):
                chosen_pid = pid
                break
    if chosen_pid is None or chosen_pid not in pages_by_pid:
        return {}

    chosen_page = pages_by_pid[chosen_pid]
    ordered_cids = list(chunks_paths_by_id.keys())

    per_cfg_transitions: dict[str, Any] = {}
    for cid in ordered_cids:
        pcs = grouped_by_cfg[cid][chosen_pid]
        c0, c1 = pcs[0], pcs[1]
        shared_len = max(0, int(c0["cleaned_end_offset"]) - int(c1["cleaned_start_offset"]))
        entry: dict[str, Any] = {
            "chunk_0_id": c0["chunk_id"],
            "chunk_0_offsets": [c0["cleaned_start_offset"], c0["cleaned_end_offset"]],
            "chunk_0_tail_excerpt": c0["chunk_text"][-120:],
            "chunk_1_id": c1["chunk_id"],
            "chunk_1_offsets": [c1["cleaned_start_offset"], c1["cleaned_end_offset"]],
            "shared_overlap_characters": shared_len,
            "chunk_1_head_excerpt": c1["chunk_text"][:120],
            "chunk_1_post_overlap_continuation_excerpt": c1["chunk_text"][shared_len : shared_len + 120],
        }
        if "boundary_level_selected" in c0:
            entry["chunk_0_boundary_level"] = c0["boundary_level_selected"]
            entry["chunk_1_boundary_level"] = c1["boundary_level_selected"]
        per_cfg_transitions[cid] = entry

    result: dict[str, Any] = {
        "example_page_id": chosen_pid,
        "example_filename": chosen_page["filename"],
        "example_page_number": chosen_page["page_number"],
        "page_cleaned_length": chosen_page["cleaned_character_count"],
        "configurations": per_cfg_transitions,
    }
    # Retain explicit legacy keys when >= 2 configs exist
    c_a = ordered_cids[0]
    c_b = ordered_cids[1]
    a0, a1 = grouped_by_cfg[c_a][chosen_pid][:2]
    b0, b1 = grouped_by_cfg[c_b][chosen_pid][:2]
    shared_b = max(0, int(b0["cleaned_end_offset"]) - int(b1["cleaned_start_offset"]))
    result["no_overlap_boundary_transition"] = {
        "chunk_0_id": a0["chunk_id"],
        "chunk_0_offsets": [a0["cleaned_start_offset"], a0["cleaned_end_offset"]],
        "chunk_0_tail_excerpt": a0["chunk_text"][-120:],
        "chunk_1_id": a1["chunk_id"],
        "chunk_1_offsets": [a1["cleaned_start_offset"], a1["cleaned_end_offset"]],
        "chunk_1_head_excerpt": a1["chunk_text"][:120],
    }
    result["overlap_boundary_transition"] = {
        "chunk_0_id": b0["chunk_id"],
        "chunk_0_offsets": [b0["cleaned_start_offset"], b0["cleaned_end_offset"]],
        "chunk_0_tail_excerpt": b0["chunk_text"][-120:],
        "chunk_1_id": b1["chunk_id"],
        "chunk_1_offsets": [b1["cleaned_start_offset"], b1["cleaned_end_offset"]],
        "shared_overlap_characters": shared_b,
        "chunk_1_overlap_prefix_excerpt": b1["chunk_text"][:min(shared_b, 120)],
        "chunk_1_post_overlap_continuation_excerpt": b1["chunk_text"][shared_b : shared_b + 120],
    }
    return result


def load_verified_runs_from_config(
    config_path: Path,
    *,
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
) -> list[dict[str, Any]]:
    """Load and independently verify pre-existing chunking runs from a config file read-only."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    cfg_bundle, _, res_cfg = load_and_validate_chunking_config(
        config_path, workspace_root=workspace_resolved
    )
    chunks_root = (
        workspace_resolved / DEFAULT_APPROVED_CHUNKS_DIR
        if chunks_dir is None
        else Path(chunks_dir)
    )
    runs: list[dict[str, Any]] = []
    for cfg in cfg_bundle["configurations"]:
        cid = cfg["configuration_id"]
        jpath, mpath = _default_output_paths_for_config(chunks_root, cfg)
        ver = verify_chunking_artifacts(
            cid,
            jpath,
            mpath,
            config_path=res_cfg,
            preprocessed_pages_path=preprocessed_pages_path,
            preprocessing_manifest_path=preprocessing_manifest_path,
            quality_report_path=quality_report_path,
            preprocessing_config_path=preprocessing_config_path,
            extracted_pages_path=extracted_pages_path,
            extraction_manifest_path=extraction_manifest_path,
            document_manifest_path=document_manifest_path,
            baseline_path=baseline_path,
            readiness_report_path=readiness_report_path,
            workspace_root=workspace_resolved,
        )
        if not ver["verified"]:
            raise ChunkingError(
                f"Existing chunking artifacts failed read-only verification for {cid}: {ver['errors']}"
            )
        manifest = json.loads(Path(mpath).read_text(encoding="utf-8"))
        runs.append(
            {
                "configuration_id": cid,
                "config_path": res_cfg,
                "readiness_status": CHUNKING_ARTIFACT_VERIFIED,
                "chunks_jsonl_path": Path(jpath),
                "chunks_jsonl_sha256": ver["chunks_jsonl_sha256"],
                "chunks_jsonl_size_bytes": ver["chunks_jsonl_size_bytes"],
                "chunking_manifest_path": Path(mpath),
                "chunking_manifest_sha256": ver["chunking_manifest_sha256"],
                "chunking_manifest_size_bytes": Path(mpath).stat().st_size,
                "manifest": manifest,
            }
        )
    return runs


def compare_chunking_configurations(
    run_results: list[dict[str, Any]],
    *,
    config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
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
    """Compare verified chunking configurations using measured structural metrics only."""
    if len(run_results) < 2:
        raise ChunkingError("At least two chunking runs are required for structural comparison.")

    workspace_resolved = _resolve_workspace_root(workspace_root)
    verifications: list[dict[str, Any]] = []
    manifests_by_id: dict[str, dict[str, Any]] = {}
    storage_bytes_by_id: dict[str, int] = {}

    for rr in run_results:
        cid = rr["configuration_id"]
        ver = verify_chunking_artifacts(
            cid,
            rr["chunks_jsonl_path"],
            rr["chunking_manifest_path"],
            config_path=rr.get("config_path", config_path),
            preprocessed_pages_path=preprocessed_pages_path,
            preprocessing_manifest_path=preprocessing_manifest_path,
            quality_report_path=quality_report_path,
            preprocessing_config_path=preprocessing_config_path,
            extracted_pages_path=extracted_pages_path,
            extraction_manifest_path=extraction_manifest_path,
            document_manifest_path=document_manifest_path,
            baseline_path=baseline_path,
            readiness_report_path=readiness_report_path,
            workspace_root=workspace_resolved,
        )
        verifications.append(ver)
        if not ver["verified"]:
            raise ChunkingError(
                f"Cannot generate comparison report; verification failed for {cid}: {ver['errors']}"
            )
        man = json.loads(Path(rr["chunking_manifest_path"]).read_text(encoding="utf-8"))
        manifests_by_id[cid] = man
        storage_bytes_by_id[cid] = int(rr["chunks_jsonl_size_bytes"]) + int(rr["chunking_manifest_size_bytes"])

    ordered_ids = [r["configuration_id"] for r in run_results]
    base_id = ordered_ids[0]
    over_id = ordered_ids[1]
    base_man = manifests_by_id[base_id]
    over_man = manifests_by_id[over_id]

    metrics_by_config: dict[str, dict[str, Any]] = {}
    for cid, ver in zip(ordered_ids, verifications):
        man = manifests_by_id[cid]
        pc = man["processed_counts"]
        cs = man["chunk_statistics"]
        pages_total = int(pc["page_count"])
        chunks_per_page_vals = [
            round(d["chunk_count"] / d["processed_page_count"], 4) if d["processed_page_count"] else 0.0
            for d in man["documents"]
        ]
        uniq_cov = int(cs["unique_source_character_coverage"])
        total_cc = int(cs["total_chunk_characters"])
        rep_cov = int(cs["repeated_source_character_coverage"])
        int_bounds = int(cs.get("internal_boundary_count", max(0, pc["chunk_count"] - pc.get("chunked_page_count", pages_total))))
        mid_splits = int(cs["mid_word_boundary_splits"])
        sent_splits = int(cs["potential_sentence_boundary_splits"])

        cfg_metrics: dict[str, Any] = {
            "configuration_sha256": man["configuration_sha256"],
            "strategy": man["configuration"]["strategy"],
            "chunk_size": man["configuration"]["chunk_size"],
            "chunk_overlap": man["configuration"]["chunk_overlap"],
            "step_size": man["configuration"]["step_size"],
            "total_chunks": pc["chunk_count"],
            "unique_chunk_ids": pc["unique_chunk_id_count"],
            "chunks_per_document_average": round(pc["chunk_count"] / pc["document_count"], 2) if pc["document_count"] else 0.0,
            "chunks_per_page_average": round(pc["chunk_count"] / pages_total, 4) if pages_total else 0.0,
            "chunks_per_page_doc_avg_min": min(chunks_per_page_vals) if chunks_per_page_vals else 0.0,
            "chunks_per_page_doc_avg_max": max(chunks_per_page_vals) if chunks_per_page_vals else 0.0,
            "minimum_chunk_length": cs["minimum_chunk_length"],
            "maximum_chunk_length": cs["maximum_chunk_length"],
            "average_chunk_length": cs["average_chunk_length"],
            "median_chunk_length": cs["median_chunk_length"],
            "total_chunk_characters": total_cc,
            "unique_source_character_coverage": uniq_cov,
            "repeated_source_character_coverage": rep_cov,
            "overlap_duplication_ratio": cs["overlap_duplication_ratio"],
            "repeated_share_of_total_chunk_chars": (
                round(rep_cov / total_cc, 6) if total_cc > 0 else 0.0
            ),
            "duplication_ratio_denominators": {
                "overlap_duplication_ratio": "repeated_source_character_coverage / unique_source_character_coverage",
                "repeated_share_of_total_chunk_chars": "repeated_source_character_coverage / total_chunk_characters",
            },
            "actual_overlap_statistics": ver["actual_overlap_statistics"],
            "short_final_chunks": cs["short_final_chunks_count"],
            "short_tail_multi_chunk_pages": cs["short_tail_multi_chunk_pages_count"],
            "empty_chunks": pc["empty_chunks_count"],
            "whitespace_only_chunks": pc["whitespace_only_chunks_count"],
            "internal_boundary_count": int_bounds,
            "potential_sentence_boundary_splits": sent_splits,
            "mid_word_boundary_splits": mid_splits,
            "normalized_boundary_rates": {
                "potential_sentence_splits_per_internal_boundary": (
                    round(sent_splits / int_bounds, 6) if int_bounds > 0 else 0.0
                ),
                "mid_word_splits_per_internal_boundary": (
                    round(mid_splits / int_bounds, 6) if int_bounds > 0 else 0.0
                ),
                "potential_sentence_splits_per_1k_source_chars": (
                    round(sent_splits * 1000.0 / uniq_cov, 6) if uniq_cov > 0 else 0.0
                ),
                "mid_word_splits_per_1k_source_chars": (
                    round(mid_splits * 1000.0 / uniq_cov, 6) if uniq_cov > 0 else 0.0
                ),
            },
            "evidence_mapping_success": ver["verified"] and man["evidence_mapping_results"]["all_chunks_mapped_via_recover_original_span"],
            "evidence_mapping_breakdown": man["evidence_mapping_results"],
            "quality_warnings_propagated_count": man["inherited_warning_summary"]["inherited_warnings_count"],
            "warning_pages_propagated_count": man["inherited_warning_summary"]["pages_with_inherited_warnings_count"],
            "processing_duration_seconds": man["processing_duration_seconds"],
            "chunks_jsonl_size_bytes": man["outputs"]["chunks_jsonl"]["size_bytes"],
            "chunking_manifest_size_bytes": Path(
                next(r["chunking_manifest_path"] for r in run_results if r["configuration_id"] == cid)
            ).stat().st_size,
            "total_artifact_storage_bytes": storage_bytes_by_id[cid],
            "chunks_jsonl_sha256": ver["chunks_jsonl_sha256"],
            "chunking_manifest_sha256": ver["chunking_manifest_sha256"],
        }
        if "recursive_boundary_analysis" in man:
            cfg_metrics["recursive_boundary_analysis"] = man["recursive_boundary_analysis"]
        metrics_by_config[cid] = cfg_metrics

    docs_by_cfg_doc = {
        cid: {d["document_id"]: d for d in manifests_by_id[cid]["documents"]}
        for cid in ordered_ids
    }
    base_docs = docs_by_cfg_doc[base_id]
    over_docs = docs_by_cfg_doc[over_id]
    per_doc_cmp: list[dict[str, Any]] = []
    for did in sorted(base_docs.keys()):
        bd = base_docs[did]
        od = over_docs[did]
        per_cfg_doc: dict[str, Any] = {}
        for cid in ordered_ids:
            dc = docs_by_cfg_doc[cid][did]
            per_cfg_doc[cid] = {
                "chunk_count": dc["chunk_count"],
                "source_cleaned_characters": dc["source_cleaned_characters"],
                "unique_covered_characters": dc["unique_covered_characters"],
                "repeated_characters": dc["repeated_characters"],
                "overlap_duplication_ratio": dc["overlap_duplication_ratio"],
                "average_chunk_length": dc["average_chunk_length"],
                "median_chunk_length": dc["median_chunk_length"],
                "potential_sentence_boundary_splits": dc["potential_sentence_boundary_splits"],
                "mid_word_boundary_splits": dc["mid_word_boundary_splits"],
                **(
                    {"actual_adjacent_overlap_stats": dc["actual_adjacent_overlap_stats"]}
                    if "actual_adjacent_overlap_stats" in dc
                    else {}
                ),
                **(
                    {"recursive_boundary_counts": dc["recursive_boundary_counts"]}
                    if "recursive_boundary_counts" in dc
                    else {}
                ),
            }
        doc_row: dict[str, Any] = {
            "document_id": did,
            "filename": bd["filename"],
            "page_count": bd["processed_page_count"],
            "source_cleaned_characters": bd["source_cleaned_characters"],
            "pages_with_inherited_warnings_count": bd["pages_with_inherited_warnings_count"],
            "inherited_warnings_count": bd["inherited_warnings_count"],
            "evidence_mapping_status": "VERIFIED" if bd["chunk_count"] >= 0 else "UNKNOWN",
            "configurations": per_cfg_doc,
            # Preserve flat baseline/second-config fields for M03-A compatibility
            "chunks_no_overlap": bd["chunk_count"],
            "chunks_with_overlap": od["chunk_count"],
            "additional_chunks_from_overlap": od["chunk_count"] - bd["chunk_count"],
            "unique_character_coverage_no_overlap": bd["unique_covered_characters"],
            "unique_character_coverage_with_overlap": od["unique_covered_characters"],
            "average_chunk_length_no_overlap": bd["average_chunk_length"],
            "average_chunk_length_with_overlap": od["average_chunk_length"],
            "repeated_characters_no_overlap": bd["repeated_characters"],
            "repeated_characters_with_overlap": od["repeated_characters"],
        }
        per_doc_cmp.append(doc_row)

    examples = _collect_representative_examples(
        preprocessed_pages_path=_resolve_inside_workspace(
            preprocessed_pages_path, workspace_resolved, label="Preprocessed pages"
        ),
        chunks_paths_by_id={r["configuration_id"]: Path(r["chunks_jsonl_path"]) for r in run_results},
    )

    c0 = metrics_by_config[base_id]["total_chunks"]
    c1 = metrics_by_config[over_id]["total_chunks"]
    ch0 = metrics_by_config[base_id]["total_chunk_characters"]
    ch1 = metrics_by_config[over_id]["total_chunk_characters"]

    deltas_vs_baseline: dict[str, Any] = {}
    for cid in ordered_ids[1:]:
        mc = metrics_by_config[cid]
        deltas_vs_baseline[cid] = {
            "baseline_configuration_id": base_id,
            "chunk_count_delta": mc["total_chunks"] - c0,
            "chunk_count_multiplier": round(mc["total_chunks"] / c0, 4) if c0 else 0.0,
            "total_chunk_characters_delta": mc["total_chunk_characters"] - ch0,
            "total_chunk_characters_multiplier": round(mc["total_chunk_characters"] / ch0, 4) if ch0 else 0.0,
            "mid_word_splits_delta": mc["mid_word_boundary_splits"] - metrics_by_config[base_id]["mid_word_boundary_splits"],
            "potential_sentence_splits_delta": mc["potential_sentence_boundary_splits"] - metrics_by_config[base_id]["potential_sentence_boundary_splits"],
            "additional_storage_bytes": storage_bytes_by_id[cid] - storage_bytes_by_id[base_id],
        }

    return {
        "comparison_schema_version": "1.0.0",
        "chunking_schema_version": CHUNKING_SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "configurations_compared": ordered_ids,
        "structural_metrics_by_configuration": metrics_by_config,
        "deltas_vs_baseline": deltas_vs_baseline,
        "deltas_overlap_minus_baseline": {
            "baseline_configuration_id": base_id,
            "overlap_configuration_id": over_id,
            "chunk_count_delta": c1 - c0,
            "chunk_count_multiplier": round(c1 / c0, 4) if c0 else 0.0,
            "total_chunk_characters_delta": ch1 - ch0,
            "total_chunk_characters_multiplier": round(ch1 / ch0, 4) if ch0 else 0.0,
            "additional_storage_bytes": storage_bytes_by_id[over_id] - storage_bytes_by_id[base_id],
        },
        "per_document_comparison": per_doc_cmp,
        "representative_chunk_examples": examples,
        "variable_overlap_interpretation_note": (
            "Recursive overlap follows complete_units_up_to_target (<= chunk_overlap and fitting before "
            "the next unit inside chunk_size), yielding variable transition overlaps in [0, 200] rather than "
            "a fixed 200-character constant step. Overlap duplication ratio should always be read alongside "
            "normalized split rates and actual adjacent overlap distribution."
        ),
        "evaluation_scope_note": (
            "Structural comparison ONLY: measures character counts, interval coverage, overlap duplication, "
            "storage overhead, and heuristic split boundaries. Does NOT claim improvement in retrieval accuracy, "
            "answer quality, or LLM performance. Retrieval evaluation is deferred to M11-M13."
        ),
    }


def write_chunking_comparison_report(
    comparison: dict[str, Any],
    output_path: Path = DEFAULT_COMPARISON_REPORT_PATH,
    *,
    approved_reports_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Safely and atomically write a chunking comparison JSON report inside ``reports/``."""
    metrics_map = comparison.get("structural_metrics_by_configuration", {})
    includes_recursive = any(
        isinstance(m, dict) and m.get("strategy") == STRATEGY_RECURSIVE
        for m in metrics_map.values()
    )
    if includes_recursive and Path(output_path).name == DEFAULT_COMPARISON_REPORT_PATH.name:
        raise ChunkingWriteError(
            "Refusing to overwrite protected M03-A report 'M03-A_CHUNKING_COMPARISON.json' with a recursive comparison."
        )
    target = resolve_safe_comparison_report_path(
        output_path,
        approved_reports_dir=approved_reports_dir,
        workspace_root=workspace_root,
        overwrite=overwrite,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    return _atomic_write_json(comparison, target)


def run_all_chunking_configurations(
    *,
    config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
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
    approved_reports_dir: Path | None = None,
    comparison_output_path: Path = DEFAULT_COMPARISON_REPORT_PATH,
    workspace_root: Path | None = None,
    overwrite: bool = False,
    write_comparison: bool = True,
) -> dict[str, Any]:
    """Execute all configured M03-A strategies independently and publish structural comparison."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    cfg_bundle, _, _ = load_and_validate_chunking_config(
        config_path, workspace_root=workspace_resolved
    )

    runs: list[dict[str, Any]] = []
    for cfg in cfg_bundle["configurations"]:
        res = run_chunking_configuration(
            cfg["configuration_id"],
            config_path=config_path,
            preprocessed_pages_path=preprocessed_pages_path,
            preprocessing_manifest_path=preprocessing_manifest_path,
            quality_report_path=quality_report_path,
            preprocessing_config_path=preprocessing_config_path,
            extracted_pages_path=extracted_pages_path,
            extraction_manifest_path=extraction_manifest_path,
            document_manifest_path=document_manifest_path,
            baseline_path=baseline_path,
            readiness_report_path=readiness_report_path,
            approved_chunks_dir=approved_chunks_dir,
            workspace_root=workspace_resolved,
            overwrite=overwrite,
        )
        runs.append(res)

    comparison: dict[str, Any] | None = None
    comparison_path: Path | None = None
    comparison_sha: str | None = None
    if len(runs) >= 2:
        comparison = compare_chunking_configurations(
            runs,
            config_path=config_path,
            preprocessed_pages_path=preprocessed_pages_path,
            preprocessing_manifest_path=preprocessing_manifest_path,
            quality_report_path=quality_report_path,
            preprocessing_config_path=preprocessing_config_path,
            extracted_pages_path=extracted_pages_path,
            extraction_manifest_path=extraction_manifest_path,
            document_manifest_path=document_manifest_path,
            baseline_path=baseline_path,
            readiness_report_path=readiness_report_path,
            workspace_root=workspace_resolved,
        )
        if write_comparison:
            comparison_path = write_chunking_comparison_report(
                comparison,
                comparison_output_path,
                approved_reports_dir=approved_reports_dir,
                workspace_root=workspace_resolved,
                overwrite=overwrite,
            )
            comparison_sha = calculate_sha256(comparison_path, chunk_size=DEFAULT_CHUNK_SIZE)

    return {
        "runs": runs,
        "comparison": comparison,
        "comparison_report_path": comparison_path,
        "comparison_report_sha256": comparison_sha,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.chunking.chunking_pipeline",
        description="Run or verify M03-A fixed-size and overlapping document chunking.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CHUNKING_CONFIG_PATH)
    parser.add_argument("--config-id", type=str, default=None)
    parser.add_argument("--preprocessed-pages", type=Path, default=DEFAULT_PREPROCESSED_PAGES_PATH)
    parser.add_argument("--preprocessing-manifest", type=Path, default=DEFAULT_PREPROCESSING_MANIFEST_PATH)
    parser.add_argument("--quality-report", type=Path, default=DEFAULT_QUALITY_REPORT_PATH)
    parser.add_argument("--preprocessing-config", type=Path, default=DEFAULT_PREPROCESSING_CONFIG_PATH)
    parser.add_argument("--extracted-pages", type=Path, default=DEFAULT_EXTRACTED_PAGES_PATH)
    parser.add_argument("--extraction-manifest", type=Path, default=DEFAULT_EXTRACTION_MANIFEST_PATH)
    parser.add_argument("--document-manifest", type=Path, default=DEFAULT_DOCUMENT_MANIFEST_PATH)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--readiness-report", type=Path, default=DEFAULT_DATA_READINESS_REPORT_PATH)
    parser.add_argument("--no-readiness-report", action="store_true")
    parser.add_argument("--chunks-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--comparison-output", type=Path, default=DEFAULT_COMPARISON_REPORT_PATH)
    parser.add_argument(
        "--compare-existing-config",
        action="append",
        type=Path,
        default=None,
        help="Optional existing config file(s) whose pre-generated artifacts are verified read-only and included in comparison.",
    )
    parser.add_argument("--workspace-root", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for M03-A corpus chunking and standalone verification."""
    _configure_utf8_streams()
    args = _build_arg_parser().parse_args(argv)
    workspace_resolved = _resolve_workspace_root(args.workspace_root)
    baseline = None if args.no_baseline else args.baseline
    readiness_rep = None if args.no_readiness_report else args.readiness_report

    try:
        cfg_bundle, _, _ = load_and_validate_chunking_config(
            args.config, workspace_root=workspace_resolved
        )
        selected_cfgs = (
            [_select_config(cfg_bundle, args.config_id)]
            if args.config_id
            else cfg_bundle["configurations"]
        )
        chunks_root = (
            workspace_resolved / DEFAULT_APPROVED_CHUNKS_DIR
            if args.chunks_dir is None
            else Path(args.chunks_dir)
        )

        if args.verify_only:
            results = []
            all_ok = True
            for cfg in selected_cfgs:
                jpath, mpath = _default_output_paths_for_config(chunks_root, cfg)
                ver = verify_chunking_artifacts(
                    cfg["configuration_id"],
                    jpath,
                    mpath,
                    config_path=args.config,
                    preprocessed_pages_path=args.preprocessed_pages,
                    preprocessing_manifest_path=args.preprocessing_manifest,
                    quality_report_path=args.quality_report,
                    preprocessing_config_path=args.preprocessing_config,
                    extracted_pages_path=args.extracted_pages,
                    extraction_manifest_path=args.extraction_manifest,
                    document_manifest_path=args.document_manifest,
                    baseline_path=baseline,
                    readiness_report_path=readiness_rep,
                    workspace_root=workspace_resolved,
                )
                results.append(ver)
                all_ok = all_ok and ver["verified"]
            print(json.dumps({"mode": "verify-only", "verified": all_ok, "results": results}, indent=2, ensure_ascii=False))
            return 0 if all_ok else 1

        if args.config_id:
            res = run_chunking_configuration(
                args.config_id,
                config_path=args.config,
                preprocessed_pages_path=args.preprocessed_pages,
                preprocessing_manifest_path=args.preprocessing_manifest,
                quality_report_path=args.quality_report,
                preprocessing_config_path=args.preprocessing_config,
                extracted_pages_path=args.extracted_pages,
                extraction_manifest_path=args.extraction_manifest,
                document_manifest_path=args.document_manifest,
                baseline_path=baseline,
                readiness_report_path=readiness_rep,
                approved_chunks_dir=args.chunks_dir,
                workspace_root=workspace_resolved,
                overwrite=args.overwrite,
            )
            payload = {
                "mode": "single-config",
                "configuration_id": res["configuration_id"],
                "readiness_status": res["readiness_status"],
                "chunks_jsonl_sha256": res["chunks_jsonl_sha256"],
                "chunking_manifest_sha256": res["chunking_manifest_sha256"],
                "chunk_count": res["manifest"]["processed_counts"]["chunk_count"],
                "duration_seconds": res["manifest"]["processing_duration_seconds"],
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        full_res = run_all_chunking_configurations(
            config_path=args.config,
            preprocessed_pages_path=args.preprocessed_pages,
            preprocessing_manifest_path=args.preprocessing_manifest,
            quality_report_path=args.quality_report,
            preprocessing_config_path=args.preprocessing_config,
            extracted_pages_path=args.extracted_pages,
            extraction_manifest_path=args.extraction_manifest,
            document_manifest_path=args.document_manifest,
            baseline_path=baseline,
            readiness_report_path=readiness_rep,
            approved_chunks_dir=args.chunks_dir,
            approved_reports_dir=args.reports_dir,
            comparison_output_path=args.comparison_output,
            workspace_root=workspace_resolved,
            overwrite=args.overwrite,
            write_comparison=not bool(args.compare_existing_config),
        )
        comparison_sha = full_res["comparison_report_sha256"]
        if args.compare_existing_config:
            combined_runs: list[dict[str, Any]] = []
            for ext_cfg in args.compare_existing_config:
                combined_runs.extend(
                    load_verified_runs_from_config(
                        ext_cfg,
                        preprocessed_pages_path=args.preprocessed_pages,
                        preprocessing_manifest_path=args.preprocessing_manifest,
                        quality_report_path=args.quality_report,
                        preprocessing_config_path=args.preprocessing_config,
                        extracted_pages_path=args.extracted_pages,
                        extraction_manifest_path=args.extraction_manifest,
                        document_manifest_path=args.document_manifest,
                        baseline_path=baseline,
                        readiness_report_path=readiness_rep,
                        chunks_dir=args.chunks_dir,
                        workspace_root=workspace_resolved,
                    )
                )
            combined_runs.extend(full_res["runs"])
            comparison = compare_chunking_configurations(
                combined_runs,
                config_path=args.config,
                preprocessed_pages_path=args.preprocessed_pages,
                preprocessing_manifest_path=args.preprocessing_manifest,
                quality_report_path=args.quality_report,
                preprocessing_config_path=args.preprocessing_config,
                extracted_pages_path=args.extracted_pages,
                extraction_manifest_path=args.extraction_manifest,
                document_manifest_path=args.document_manifest,
                baseline_path=baseline,
                readiness_report_path=readiness_rep,
                workspace_root=workspace_resolved,
            )
            cpath = write_chunking_comparison_report(
                comparison,
                args.comparison_output,
                approved_reports_dir=args.reports_dir,
                workspace_root=workspace_resolved,
                overwrite=args.overwrite,
            )
            comparison_sha = calculate_sha256(cpath, chunk_size=DEFAULT_CHUNK_SIZE)

        summary = {
            "mode": "all-configs",
            "runs": [
                {
                    "configuration_id": r["configuration_id"],
                    "readiness_status": r["readiness_status"],
                    "chunk_count": r["manifest"]["processed_counts"]["chunk_count"],
                    "chunks_jsonl_sha256": r["chunks_jsonl_sha256"],
                    "chunking_manifest_sha256": r["chunking_manifest_sha256"],
                    "duration_seconds": r["manifest"]["processing_duration_seconds"],
                }
                for r in full_res["runs"]
            ],
            "comparison_report_sha256": comparison_sha,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except (ChunkingError, PathSecurityError, FileExistsError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
