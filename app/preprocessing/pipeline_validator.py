"""End-to-end M01 -> M02-B -> M02-C data preparation integration validator (M02-D).

Validates cross-stage provenance, cryptographic hashes, physical page continuity,
half-open evidence offset mappings, unresolved warning preservation, configuration
freshness, and final chunking readiness before M03 without duplicating or mutating
upstream pipeline logic.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from app.ingestion.document_validator import (
    DEFAULT_CHUNK_SIZE,
    PathSecurityError,
    _atomic_write_json,
    _is_link_or_reparse_point,
    _is_non_bool_int,
    _scan_raw_directory,
    calculate_sha256,
    resolve_safe_path,
    verify_against_frozen_baseline,
)
from app.ingestion.pdf_extractor import (
    generate_page_id,
    load_and_validate_document_manifest,
    verify_extraction_artifacts,
)
from app.preprocessing.text_preprocessor import (
    DEFAULT_BASELINE_PATH,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DOCUMENT_MANIFEST_PATH,
    DEFAULT_EXTRACTED_PAGES_PATH,
    DEFAULT_EXTRACTION_MANIFEST_PATH,
    DEFAULT_PREPROCESSED_PAGES_PATH,
    DEFAULT_PREPROCESSING_MANIFEST_PATH,
    DEFAULT_QUALITY_REPORT_PATH,
    DEFAULT_RAW_DIR,
    PAGE_PREP_STATUS_EMPTY,
    PAGE_PREP_STATUS_FAILED_SOURCE,
    TransformationTracker,
    load_and_validate_preprocessing_config,
    recover_original_span,
    validate_offset_mapping,
    verify_preprocessing_artifacts,
)

DATA_READINESS_SCHEMA_VERSION = "1.0.0"
READINESS_STATUS_READY = "READY_FOR_M03_CHUNKING"
READINESS_STATUS_NOT_READY = "NOT_READY"

DEFAULT_APPROVED_REPORTS_DIR = Path("reports")
DEFAULT_DATA_READINESS_REPORT_PATH = DEFAULT_APPROVED_REPORTS_DIR / "M02_DATA_READINESS_REPORT.json"

PROTECTED_REPORT_EXACT_FILENAMES = frozenset(
    {
        "document_manifest.json",
        "frozen_corpus_baseline.json",
        "extracted_pages.jsonl",
        "extraction_manifest.json",
        "preprocessing_config.json",
        "preprocessed_pages.jsonl",
        "preprocessing_manifest.json",
        "text_quality_report.json",
    }
)


class PipelineValidationError(RuntimeError):
    """Raised when end-to-end validation gates or safe report publication fail."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _configure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _resolve_workspace_root(workspace_root: Path | None = None) -> Path:
    base = Path.cwd() if workspace_root is None else Path(workspace_root)
    if _is_link_or_reparse_point(base):
        raise PathSecurityError(
            f"Workspace root '{base.name}' cannot be a symbolic link or reparse point."
        )
    return base.resolve(strict=False)


def _resolve_inside_workspace(candidate_path: Path, workspace_root: Path, *, label: str) -> Path:
    candidate = Path(candidate_path)
    lexical_abs = (
        Path(os.path.abspath(candidate))
        if candidate.is_absolute()
        else Path(os.path.abspath(workspace_root / candidate))
    )
    if _is_link_or_reparse_point(lexical_abs):
        raise PathSecurityError(
            f"{label} path '{candidate.name}' cannot be a symbolic link, junction, or reparse point."
        )
    for parent in lexical_abs.parents:
        if parent == workspace_root:
            break
        if _is_link_or_reparse_point(parent):
            raise PathSecurityError(
                f"{label} path traverses a symbolic link, junction, or reparse point at '{parent.name}'."
            )
    try:
        resolved = (
            candidate if candidate.is_absolute() else workspace_root / candidate
        ).resolve(strict=False)
    except RuntimeError as exc:
        raise PathSecurityError(
            f"Unable to safely resolve {label} path '{candidate.name}'."
        ) from exc

    if not resolved.is_relative_to(workspace_root):
        raise PathSecurityError(
            f"{label} path '{candidate.name}' escapes the project workspace."
        )
    return resolved


def _safe_rel_posix(path: Path, workspace_root: Path) -> str:
    try:
        return path.resolve(strict=False).relative_to(workspace_root).as_posix()
    except ValueError:
        return path.name


def validate_raw_to_manifest_stage(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    document_manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    baseline_path: Path | None = DEFAULT_BASELINE_PATH,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Verify raw PDF files on disk match M01 ``document_manifest.json`` and optional baseline."""
    errors: list[str] = []
    warnings: list[str] = []
    workspace_resolved = _resolve_workspace_root(workspace_root)
    raw_resolved = _resolve_inside_workspace(raw_dir, workspace_resolved, label="Raw directory")

    try:
        doc_manifest, doc_manifest_sha, resolved_doc_manifest = load_and_validate_document_manifest(
            document_manifest_path, workspace_root=workspace_resolved
        )
    except (OSError, PathSecurityError, Exception) as exc:
        return {
            "stage": "raw_to_document_manifest",
            "passed": False,
            "errors": [f"Unable to load M01 document manifest ({type(exc).__name__}): {exc}"],
            "warnings": [],
            "documents_by_id": {},
        }

    if doc_manifest.get("corpus_preliminary_ready") is not True:
        errors.append("M01 document_manifest.json reports corpus_preliminary_ready=false.")
    if doc_manifest.get("unexpected_entries_count", 0) != 0:
        errors.append("M01 document_manifest.json reports non-zero unexpected_entries_count.")

    baseline_sha: str | None = None
    baseline_status: str | None = None
    if baseline_path is not None:
        try:
            resolved_baseline = _resolve_inside_workspace(
                baseline_path, workspace_resolved, label="Frozen corpus baseline"
            )
            baseline_sha = calculate_sha256(resolved_baseline, chunk_size=DEFAULT_CHUNK_SIZE)
            bver = verify_against_frozen_baseline(doc_manifest, resolved_baseline)
            baseline_status = bver.get("baseline_status")
            if not bver.get("benchmark_corpus_ready", False):
                errors.append(f"Frozen corpus baseline mismatch: {bver.get('errors')}")
        except (OSError, PathSecurityError) as exc:
            errors.append(f"Unable to verify frozen corpus baseline ({type(exc).__name__}): {exc}")

    # Verify live files inside raw_dir match manifest count and zero untracked files exist.
    try:
        discovered_pdfs, unexpected_entries = _scan_raw_directory(
            raw_resolved,
            project_root=workspace_resolved,
        )
        if unexpected_entries:
            errors.append(
                f"Live raw directory contains {len(unexpected_entries)} unexpected non-PDF/unsafe entry(ies)."
            )
        if len(discovered_pdfs) != doc_manifest.get("document_count"):
            errors.append(
                f"Live raw PDF count ({len(discovered_pdfs)}) disagrees with document_manifest.json ({doc_manifest.get('document_count')})."
            )
    except (OSError, PathSecurityError) as exc:
        errors.append(f"Unable to inspect live raw directory ({type(exc).__name__}): {exc}")

    docs_by_id: dict[str, dict[str, Any]] = {}
    total_live_bytes = 0
    for doc in doc_manifest.get("documents", []):
        did = doc["document_id"]
        fname = doc["filename"]
        docs_by_id[did] = doc
        try:
            resolved_pdf = resolve_safe_path(
                raw_resolved / fname, raw_resolved, project_root=workspace_resolved
            )
            if _is_link_or_reparse_point(resolved_pdf) or not resolved_pdf.is_file():
                errors.append(f"Raw PDF missing or unsafe: {fname}")
                continue
            live_size = resolved_pdf.stat().st_size
            live_sha = calculate_sha256(resolved_pdf, chunk_size=DEFAULT_CHUNK_SIZE).lower()
            total_live_bytes += live_size
            if live_size != doc["size_bytes"]:
                errors.append(
                    f"Raw PDF size changed for '{fname}': expected {doc['size_bytes']}, live {live_size}."
                )
            if live_sha != doc["sha256"].lower():
                errors.append(
                    f"Raw PDF SHA-256 mismatch for '{fname}': manifest={doc['sha256']}, live={live_sha}."
                )
        except (OSError, PathSecurityError) as exc:
            errors.append(f"Raw PDF verification failed for '{fname}' ({type(exc).__name__}): {exc}")

    if total_live_bytes != doc_manifest.get("total_size_bytes") and not errors:
        errors.append(
            f"Live raw total bytes ({total_live_bytes}) disagrees with manifest ({doc_manifest.get('total_size_bytes')})."
        )

    return {
        "stage": "raw_to_document_manifest",
        "passed": len(errors) == 0,
        "document_count": len(docs_by_id),
        "total_size_bytes": doc_manifest.get("total_size_bytes"),
        "frozen_corpus_baseline_sha256": baseline_sha,
        "frozen_baseline_status": baseline_status,
        "document_manifest_relative_path": _safe_rel_posix(resolved_doc_manifest, workspace_resolved),
        "document_manifest_sha256": doc_manifest_sha,
        "documents_by_id": docs_by_id,
        "document_manifest": doc_manifest,
        "errors": errors,
        "warnings": warnings,
    }


def validate_manifest_to_extraction_stage(
    *,
    docs_by_id: dict[str, dict[str, Any]],
    document_manifest_sha256: str,
    extracted_pages_path: Path = DEFAULT_EXTRACTED_PAGES_PATH,
    extraction_manifest_path: Path = DEFAULT_EXTRACTION_MANIFEST_PATH,
    document_manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Validate M01 -> M02-B linkage and build a lightweight page index via streaming."""
    errors: list[str] = []
    workspace_resolved = _resolve_workspace_root(workspace_root)

    ext_ver = verify_extraction_artifacts(
        extracted_pages_path,
        extraction_manifest_path,
        document_manifest_path=document_manifest_path,
        workspace_root=workspace_resolved,
    )
    if not ext_ver["verified"]:
        errors.extend(ext_ver["errors"])

    res_ext_pages = _resolve_inside_workspace(
        extracted_pages_path, workspace_resolved, label="Extracted pages JSONL"
    )
    res_ext_manifest = _resolve_inside_workspace(
        extraction_manifest_path, workspace_resolved, label="Extraction manifest"
    )

    if not res_ext_manifest.is_file() or not res_ext_pages.is_file():
        return {
            "stage": "document_manifest_to_extraction",
            "passed": False,
            "errors": errors or ["Missing M02-B extraction artifact(s)."],
            "extracted_page_index": {},
        }

    ext_manifest_sha = calculate_sha256(res_ext_manifest, chunk_size=DEFAULT_CHUNK_SIZE)
    ext_manifest = json.loads(res_ext_manifest.read_text(encoding="utf-8"))

    if ext_manifest.get("corpus_manifest_sha256") != document_manifest_sha256:
        errors.append("M02-B extraction_manifest corpus_manifest_sha256 does not match M01 manifest.")
    if ext_manifest.get("ready_for_downstream_m02c") is not True:
        errors.append("M02-B extraction_manifest reports ready_for_downstream_m02c=false.")

    ext_docs_by_id = {d["document_id"]: d for d in ext_manifest.get("documents", [])}
    if set(ext_docs_by_id.keys()) != set(docs_by_id.keys()):
        errors.append("M02-B document_id set does not match M01 document_id set.")

    for did, m01_doc in docs_by_id.items():
        ed = ext_docs_by_id.get(did)
        if ed is None:
            continue
        if ed.get("source_sha256") != m01_doc["sha256"]:
            errors.append(f"M02-B manifest source_sha256 mismatch for '{did}'.")
        if ed.get("filename") != m01_doc["filename"]:
            errors.append(f"M02-B manifest filename mismatch for '{did}'.")
        if ed.get("relative_path") != m01_doc["relative_path"]:
            errors.append(f"M02-B manifest relative_path mismatch for '{did}'.")

    # Stream extracted_pages.jsonl once to verify page provenance without storing full corpus text in RAM.
    page_index: dict[str, dict[str, Any]] = {}
    pages_per_doc: dict[str, list[int]] = defaultdict(list)
    total_chars = 0
    total_non_ws = 0
    total_words = 0

    with res_ext_pages.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.rstrip("\r\n")
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Corrupt JSON line {line_num} in extracted_pages.jsonl: {exc}")
                continue
            pid = rec.get("page_id")
            did = rec.get("document_id")
            pnum = rec.get("page_number")
            text = rec.get("text", "")

            if pid in page_index:
                errors.append(f"Duplicate page_id '{pid}' in extracted_pages.jsonl.")
                continue
            if did not in docs_by_id:
                errors.append(f"Unknown document_id '{did}' in extracted_pages.jsonl line {line_num}.")
                continue

            m01_doc = docs_by_id[did]
            if rec.get("source_sha256") != m01_doc["sha256"]:
                errors.append(f"Source SHA-256 mismatch in extracted page '{pid}'.")
            if rec.get("source_filename") != m01_doc["filename"]:
                errors.append(f"Source filename mismatch in extracted page '{pid}'.")
            if not _is_non_bool_int(pnum) or pnum < 1:
                errors.append(f"Invalid physical page_number '{pnum}' in '{pid}'.")
                continue
            if pid != generate_page_id(did, pnum):
                errors.append(f"Non-deterministic page_id '{pid}' for doc '{did}' page {pnum}.")

            actual_tsha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if rec.get("page_status") != "PAGE_EXTRACTION_FAILED" and rec.get("text_sha256") != actual_tsha:
                errors.append(f"Extracted page '{pid}' text_sha256 does not match raw extracted text.")

            nwc = sum(1 for ch in text if not ch.isspace())
            wc = len(text.split())
            total_chars += len(text)
            total_non_ws += nwc
            total_words += wc
            pages_per_doc[did].append(pnum)

            page_index[pid] = {
                "document_id": did,
                "page_id": pid,
                "page_number": pnum,
                "total_document_pages": rec.get("total_document_pages"),
                "source_filename": rec.get("source_filename"),
                "source_relative_path": rec.get("source_relative_path"),
                "source_sha256": rec.get("source_sha256"),
                "page_status": rec.get("page_status"),
                "character_count": len(text),
                "non_whitespace_character_count": nwc,
                "word_count": wc,
                "text_sha256": rec.get("text_sha256"),
            }

    for did, ed in ext_docs_by_id.items():
        seq = pages_per_doc.get(did, [])
        expected_n = ed.get("page_count", 0)
        if seq != list(range(1, expected_n + 1)):
            errors.append(
                f"Extracted physical page sequence for '{did}' is not contiguous 1..{expected_n} (got {seq})."
            )

    ext_summary = ext_manifest.get("summary", {})
    if ext_summary.get("total_characters") != total_chars:
        errors.append("Extraction manifest total_characters mismatch against extracted JSONL.")
    if ext_summary.get("total_words") != total_words:
        errors.append("Extraction manifest total_words mismatch against extracted JSONL.")

    return {
        "stage": "document_manifest_to_extraction",
        "passed": len(errors) == 0,
        "extracted_pages_relative_path": _safe_rel_posix(res_ext_pages, workspace_resolved),
        "extracted_pages_sha256": ext_ver["pages_jsonl_sha256"],
        "extracted_pages_size_bytes": res_ext_pages.stat().st_size,
        "extraction_manifest_relative_path": _safe_rel_posix(res_ext_manifest, workspace_resolved),
        "extraction_manifest_sha256": ext_manifest_sha,
        "document_count": len(ext_docs_by_id),
        "page_count": len(page_index),
        "total_characters": total_chars,
        "total_non_whitespace_characters": total_non_ws,
        "total_words": total_words,
        "extracted_page_index": page_index,
        "extraction_manifest": ext_manifest,
        "errors": errors,
    }


def validate_extraction_to_preprocessing_stage(
    *,
    docs_by_id: dict[str, dict[str, Any]],
    extracted_page_index: dict[str, dict[str, Any]],
    extraction_manifest_sha256: str,
    extracted_pages_sha256: str,
    document_manifest_sha256: str,
    baseline_sha256: str | None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    extracted_pages_path: Path = DEFAULT_EXTRACTED_PAGES_PATH,
    extraction_manifest_path: Path = DEFAULT_EXTRACTION_MANIFEST_PATH,
    document_manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    preprocessed_pages_path: Path = DEFAULT_PREPROCESSED_PAGES_PATH,
    preprocessing_manifest_path: Path = DEFAULT_PREPROCESSING_MANIFEST_PATH,
    quality_report_path: Path = DEFAULT_QUALITY_REPORT_PATH,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Validate M02-B -> M02-C linkage, counts, offset mappings, and preserved quality warnings."""
    errors: list[str] = []
    warnings: list[str] = []
    workspace_resolved = _resolve_workspace_root(workspace_root)

    try:
        cfg, cfg_sha256, res_cfg = load_and_validate_preprocessing_config(
            config_path, workspace_root=workspace_resolved
        )
    except Exception as exc:
        return {
            "stage": "extraction_to_preprocessing",
            "passed": False,
            "errors": [f"Invalid preprocessing config ({type(exc).__name__}): {exc}"],
            "warnings": [],
        }

    prep_ver = verify_preprocessing_artifacts(
        preprocessed_pages_path,
        preprocessing_manifest_path,
        quality_report_path,
        config_path=res_cfg,
        extracted_pages_path=extracted_pages_path,
        extraction_manifest_path=extraction_manifest_path,
        document_manifest_path=document_manifest_path,
        workspace_root=workspace_resolved,
    )
    if not prep_ver["verified"]:
        errors.extend(prep_ver["errors"])

    res_prep_pages = _resolve_inside_workspace(
        preprocessed_pages_path, workspace_resolved, label="Preprocessed pages JSONL"
    )
    res_prep_manifest = _resolve_inside_workspace(
        preprocessing_manifest_path, workspace_resolved, label="Preprocessing manifest"
    )
    res_qreport = _resolve_inside_workspace(
        quality_report_path, workspace_resolved, label="Text quality report"
    )

    if not (res_prep_pages.is_file() and res_prep_manifest.is_file() and res_qreport.is_file()):
        return {
            "stage": "extraction_to_preprocessing",
            "passed": False,
            "errors": errors or ["Missing M02-C preprocessing artifact(s)."],
            "warnings": [],
        }

    prep_manifest_sha = calculate_sha256(res_prep_manifest, chunk_size=DEFAULT_CHUNK_SIZE)
    qreport_sha = calculate_sha256(res_qreport, chunk_size=DEFAULT_CHUNK_SIZE)
    prep_manifest = json.loads(res_prep_manifest.read_text(encoding="utf-8"))
    qreport = json.loads(res_qreport.read_text(encoding="utf-8"))

    if prep_manifest.get("ready_for_downstream_m03") is not True:
        errors.append("M02-C preprocessing_manifest.json reports ready_for_downstream_m03=false.")
    if prep_manifest.get("preprocessing_config_version") != cfg["preprocessing_config_version"]:
        errors.append("Preprocessing manifest config version disagrees with configs/preprocessing_config.json.")
    if qreport.get("preprocessing_config_sha256") != cfg_sha256:
        errors.append("Text quality report config SHA-256 disagrees with current preprocessing_config.json.")

    inputs_meta = prep_manifest.get("inputs", {})
    if inputs_meta.get("document_manifest_sha256") != document_manifest_sha256:
        errors.append("Preprocessing manifest document_manifest_sha256 disagrees with M01.")
    if inputs_meta.get("extraction_manifest_sha256") != extraction_manifest_sha256:
        errors.append("Preprocessing manifest extraction_manifest_sha256 disagrees with M02-B.")
    if inputs_meta.get("extracted_pages_sha256") != extracted_pages_sha256:
        errors.append("Preprocessing manifest extracted_pages_sha256 disagrees with M02-B JSONL.")
    if baseline_sha256 is not None and inputs_meta.get("frozen_corpus_baseline_sha256") != baseline_sha256:
        errors.append("Preprocessing manifest frozen_corpus_baseline_sha256 disagrees with baseline file.")

    # Stream preprocessed_pages.jsonl and reconcile every single page & mapping against extracted_page_index.
    seen_pids: set[str] = set()
    doc_agg: dict[str, dict[str, Any]] = {
        did: {
            "pages": 0,
            "page_numbers": [],
            "orig_chars": 0,
            "clean_chars": 0,
            "orig_nwc": 0,
            "clean_nwc": 0,
            "orig_words": 0,
            "clean_words": 0,
            "warnings_pages": 0,
            "tracker": TransformationTracker(),
        }
        for did in docs_by_id
    }
    warning_page_messages: dict[str, list[str]] = {}
    corpus_tracker = TransformationTracker()
    mapping_count = 0
    mapping_segments_total = 0
    mapping_removed_spans_total = 0

    with res_prep_pages.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.rstrip("\r\n")
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Corrupt JSON line {line_num} in preprocessed_pages.jsonl: {exc}")
                continue

            pid = rec.get("page_id")
            did = rec.get("document_id")
            if pid in seen_pids:
                errors.append(f"Duplicate page_id '{pid}' in preprocessed_pages.jsonl.")
                continue
            seen_pids.add(pid)

            if pid not in extracted_page_index:
                errors.append(f"Preprocessed page '{pid}' missing from extracted_pages.jsonl.")
                continue
            if did not in docs_by_id:
                errors.append(f"Preprocessed page '{pid}' has unknown document_id '{did}'.")
                continue

            ext_ref = extracted_page_index[pid]
            m01_ref = docs_by_id[did]

            if rec.get("preprocessing_config_version") != cfg["preprocessing_config_version"]:
                errors.append(f"Page '{pid}' config version mismatch.")
            if rec.get("preprocessing_config_sha256") != cfg_sha256:
                errors.append(f"Page '{pid}' config SHA-256 mismatch.")
            if rec.get("document_id") != ext_ref["document_id"]:
                errors.append(f"Page '{pid}' document_id mismatch vs extracted record.")
            if rec.get("page_number") != ext_ref["page_number"]:
                errors.append(f"Page '{pid}' physical page_number mismatch vs extracted record.")
            if rec.get("total_document_pages") != ext_ref["total_document_pages"]:
                errors.append(f"Page '{pid}' total_document_pages mismatch vs extracted record.")
            if rec.get("source_sha256") != m01_ref["sha256"]:
                errors.append(f"Page '{pid}' source_sha256 mismatch vs M01.")
            if rec.get("source_filename") != m01_ref["filename"] or rec.get("filename") != m01_ref["filename"]:
                errors.append(f"Page '{pid}' filename mismatch vs M01.")
            if rec.get("source_relative_path") != m01_ref["relative_path"]:
                errors.append(f"Page '{pid}' relative_path mismatch vs M01.")
            if rec.get("original_text_sha256") != ext_ref["text_sha256"]:
                errors.append(f"Page '{pid}' original_text_sha256 disagrees with M02-B raw text SHA-256.")
            if rec.get("original_character_count") != ext_ref["character_count"]:
                errors.append(f"Page '{pid}' original_character_count disagrees with M02-B.")
            if rec.get("original_word_count") != ext_ref["word_count"]:
                errors.append(f"Page '{pid}' original_word_count disagrees with M02-B.")

            ctext = rec.get("cleaned_text", "")
            c_nwc = sum(1 for ch in ctext if not ch.isspace())
            c_words = len(ctext.split())
            if rec.get("cleaned_non_whitespace_character_count") != c_nwc:
                errors.append(f"Page '{pid}' cleaned_non_whitespace_character_count mismatch.")

            smap = rec.get("span_mapping")
            map_errs = validate_offset_mapping(smap, ext_ref["character_count"], len(ctext))
            if map_errs:
                errors.append(f"Page '{pid}' invalid span_mapping: {'; '.join(map_errs)}")
            else:
                mapping_count += 1
                mapping_segments_total += int(smap["segment_count"])
                mapping_removed_spans_total += int(smap["removed_span_count"])
                try:
                    if len(ctext) > 0:
                        o0, o1 = recover_original_span(smap, 0, len(ctext))
                        if not (0 <= o0 <= o1 <= ext_ref["character_count"]):
                            errors.append(f"Page '{pid}' recovered full span out of range.")
                except ValueError as exc:
                    errors.append(f"Page '{pid}' span recovery failure: {exc}")

            qwarns = rec.get("quality_warnings", [])
            if qwarns:
                warning_page_messages[pid] = list(qwarns)

            d = doc_agg[did]
            d["pages"] += 1
            d["page_numbers"].append(rec["page_number"])
            d["orig_chars"] += ext_ref["character_count"]
            d["clean_chars"] += len(ctext)
            d["orig_nwc"] += ext_ref["non_whitespace_character_count"]
            d["clean_nwc"] += c_nwc
            d["orig_words"] += ext_ref["word_count"]
            d["clean_words"] += c_words
            if qwarns:
                d["warnings_pages"] += 1
            d["tracker"].merge(rec.get("transformation_counts", {}))
            corpus_tracker.merge(rec.get("transformation_counts", {}))

            if rec.get("preprocessing_status") == PAGE_PREP_STATUS_FAILED_SOURCE:
                errors.append(f"Page '{pid}' reports SOURCE_EXTRACTION_FAILED.")
            if rec.get("preprocessing_status") == PAGE_PREP_STATUS_EMPTY:
                warnings.append(f"Page '{pid}' cleaned text is EMPTY_OR_WHITESPACE.")

    missing_pids = sorted(set(extracted_page_index.keys()) - seen_pids)
    if missing_pids:
        errors.append(f"Preprocessed JSONL is missing {len(missing_pids)} page_id(s), e.g. {missing_pids[0]}.")

    # Reconcile document-level counts & transformations against preprocessing_manifest.json
    manifest_docs = {d["document_id"]: d for d in prep_manifest.get("documents", [])}
    if set(manifest_docs.keys()) != set(docs_by_id.keys()):
        errors.append("preprocessing_manifest.json documents list does not match M01 document IDs.")
    for did, agg in doc_agg.items():
        md = manifest_docs.get(did)
        if md is None:
            continue
        if md.get("processed_page_count") != agg["pages"]:
            errors.append(f"Document '{did}' manifest page count mismatch.")
        if md.get("original_character_count") != agg["orig_chars"] or md.get("cleaned_character_count") != agg["clean_chars"]:
            errors.append(f"Document '{did}' manifest character counts do not reconcile with JSONL.")
        if md.get("original_word_count") != agg["orig_words"] or md.get("cleaned_word_count") != agg["clean_words"]:
            errors.append(f"Document '{did}' manifest word counts do not reconcile with JSONL.")
        if md.get("pages_with_warnings_count") != agg["warnings_pages"]:
            errors.append(f"Document '{did}' manifest pages_with_warnings_count mismatch.")
        if md.get("transformation_counts") != agg["tracker"].to_dict():
            errors.append(f"Document '{did}' manifest transformation_counts mismatch.")
        if agg["page_numbers"] != list(range(1, md.get("expected_page_count", 0) + 1)):
            errors.append(f"Document '{did}' preprocessed page numbers not contiguous 1..N.")

    # Verify unresolved quality warnings were never silently dropped from text_quality_report.json or manifests.
    expected_warn_count = sum(len(v) for v in warning_page_messages.values())
    if prep_manifest.get("unresolved_quality_warnings_count") != expected_warn_count:
        errors.append(
            f"Unresolved warning count mismatch in preprocessing_manifest: "
            f"manifest={prep_manifest.get('unresolved_quality_warnings_count')}, jsonl={expected_warn_count}."
        )
    if qreport.get("unresolved_quality_warnings_count") != expected_warn_count:
        errors.append(
            f"Unresolved warning count mismatch in text_quality_report: "
            f"report={qreport.get('unresolved_quality_warnings_count')}, jsonl={expected_warn_count}."
        )
    report_warn_strings = qreport.get("unresolved_quality_warnings", [])
    for pid, wlist in warning_page_messages.items():
        for wmsg in wlist:
            expected_entry = f"[{pid}] {wmsg}"
            if expected_entry not in report_warn_strings:
                errors.append(f"Quality warning for '{pid}' missing from text_quality_report.json.")

    if prep_manifest.get("transformation_totals") != corpus_tracker.to_dict():
        errors.append("Corpus transformation_totals in preprocessing_manifest disagrees with summed page records.")

    stats = prep_manifest.get("before_after_statistics", {})
    if stats.get("pages_with_quality_warnings_count") != len(warning_page_messages):
        errors.append("Corpus pages_with_quality_warnings_count disagrees with JSONL.")

    return {
        "stage": "extraction_to_preprocessing",
        "passed": len(errors) == 0,
        "preprocessing_config_relative_path": _safe_rel_posix(res_cfg, workspace_resolved),
        "preprocessing_config_version": cfg["preprocessing_config_version"],
        "preprocessing_config_sha256": cfg_sha256,
        "preprocessed_pages_relative_path": _safe_rel_posix(res_prep_pages, workspace_resolved),
        "preprocessed_pages_sha256": prep_ver["preprocessed_pages_sha256"],
        "preprocessed_pages_size_bytes": res_prep_pages.stat().st_size,
        "preprocessing_manifest_relative_path": _safe_rel_posix(res_prep_manifest, workspace_resolved),
        "preprocessing_manifest_sha256": prep_manifest_sha,
        "text_quality_report_relative_path": _safe_rel_posix(res_qreport, workspace_resolved),
        "text_quality_report_sha256": qreport_sha,
        "processed_page_count": len(seen_pids),
        "pages_with_quality_warnings_count": len(warning_page_messages),
        "unresolved_quality_warnings_count": expected_warn_count,
        "warning_page_ids": sorted(warning_page_messages.keys()),
        "mapping_validation": {
            "validated_page_mappings": mapping_count,
            "total_segments": mapping_segments_total,
            "total_removed_spans": mapping_removed_spans_total,
            "all_mappings_valid": len(errors) == 0 and mapping_count == len(seen_pids),
        },
        "before_after_statistics": stats,
        "transformation_totals": corpus_tracker.to_dict(),
        "preprocessing_manifest": prep_manifest,
        "text_quality_report": qreport,
        "errors": errors,
        "warnings": warnings,
    }


def verify_representative_evidence_recovery(
    *,
    extracted_pages_path: Path = DEFAULT_EXTRACTED_PAGES_PATH,
    preprocessed_pages_path: Path = DEFAULT_PREPROCESSED_PAGES_PATH,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Stream extracted & preprocessed pages to verify real span recovery across all documents."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    res_ext = _resolve_inside_workspace(
        extracted_pages_path, workspace_resolved, label="Extracted pages JSONL"
    )
    res_prep = _resolve_inside_workspace(
        preprocessed_pages_path, workspace_resolved, label="Preprocessed pages JSONL"
    )

    ext_texts: dict[str, str] = {}
    with res_ext.open("r", encoding="utf-8") as eh:
        for line in eh:
            s = line.strip()
            if s:
                rec = json.loads(s)
                ext_texts[rec["page_id"]] = rec["text"]

    per_doc_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    short_unchanged_fallbacks: dict[str, tuple[str, dict[str, Any], str, str, int, int]] = {}
    seen_doc_ids: set[str] = set()
    category_counts: dict[str, int] = {
        "unchanged_span": 0,
        "ligature_expansion": 0,
        "nbsp_replacement": 0,
        "whitespace_collapse": 0,
        "ui_icon_removal": 0,
        "preserved_math_or_control": 0,
        "unicode_composition": 0,
    }
    errors: list[str] = []

    with res_prep.open("r", encoding="utf-8") as ph:
        for line in ph:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            pid = rec["page_id"]
            did = rec["document_id"]
            seen_doc_ids.add(did)
            ctext = rec["cleaned_text"]
            otext = ext_texts.get(pid)
            if otext is None:
                errors.append(f"Missing extracted text for '{pid}' during evidence recovery check.")
                continue
            smap = rec["span_mapping"]

            for seg in smap.get("segments", []):
                o0, o1, c0, c1, op = seg
                # Pick at most a small representative set per document + global category coverage.
                cat: str | None = None
                if op == "unchanged" and (c1 - c0) >= 24:
                    cat = "unchanged_span"
                elif op == "unchanged" and (c1 - c0) >= 1 and did not in short_unchanged_fallbacks:
                    short_unchanged_fallbacks[did] = (pid, smap, ctext, otext, c0, c1)
                elif "ligature" in op:
                    cat = "ligature_expansion"
                elif "nbsp" in op:
                    cat = "nbsp_replacement"
                elif "ws_horiz" in op or "ws_indent" in op:
                    cat = "whitespace_collapse"
                elif "pua_explicit" in op:
                    cat = "ui_icon_removal"
                elif "unicode_nfc" in op:
                    cat = "unicode_composition"

                if cat is None:
                    continue

                if c1 > c0:
                    # Take bounded window around the segment in cleaned text
                    q0 = max(0, c0 - 6)
                    q1 = min(len(ctext), c1 + 6)
                    if cat == "unchanged_span":
                        q0 = c0
                        q1 = min(c1, c0 + 40)
                else:
                    # Removed span (c0 == c1): test tight surrounding context if available
                    q0 = max(0, c0 - 5)
                    q1 = min(len(ctext), c1 + 5)

                if q0 == q1:
                    continue

                rec_o0, rec_o1 = recover_original_span(smap, q0, q1)
                clean_sub = ctext[q0:q1]
                orig_sub = otext[rec_o0:rec_o1]

                # Basic soundness checks per category
                if cat == "unchanged_span" and clean_sub != orig_sub:
                    errors.append(f"Unchanged span mismatch on {pid} [{q0}:{q1}].")
                elif cat == "ligature_expansion" and not any(
                    ch in orig_sub for ch in ("\ufb00", "\ufb01", "\ufb02", "\ufb03", "\ufb04", "\ufb05", "\ufb06")
                ):
                    errors.append(f"Ligature recovery missed source glyph on {pid}.")
                elif cat == "nbsp_replacement" and "\u00a0" not in orig_sub:
                    errors.append(f"NBSP recovery missed U+00A0 on {pid}.")
                elif cat == "ui_icon_removal" and not any(
                    0xE000 <= ord(ch) <= 0xF8FF for ch in orig_sub
                ):
                    errors.append(f"UI icon recovery missed source PUA glyph on {pid}.")

                category_counts[cat] += 1
                if len(per_doc_samples[did]) < 2 and not any(
                    ex["category"] == cat for ex in per_doc_samples[did]
                ):
                    per_doc_samples[did].append(
                        {
                            "page_id": pid,
                            "category": cat,
                            "cleaned_span": [q0, q1],
                            "recovered_original_span": [rec_o0, rec_o1],
                            "cleaned_excerpt": clean_sub[:60],
                            "original_excerpt": orig_sub[:60],
                        }
                    )

            # Check preserved math or control glyphs inside cleaned_text recover exact source glyph!
            for idx, ch in enumerate(ctext):
                if (0xE000 <= ord(ch) <= 0xF8FF) or (ord(ch) < 32 and ch not in "\n\r\t"):
                    q0 = max(0, idx - 5)
                    q1 = min(len(ctext), idx + 6)
                    rec_o0, rec_o1 = recover_original_span(smap, q0, q1)
                    if ch not in otext[rec_o0:rec_o1]:
                        errors.append(f"Preserved special char U+{ord(ch):04X} not recovered on {pid}.")
                    else:
                        category_counts["preserved_math_or_control"] += 1
                        if len(per_doc_samples[did]) < 3 and not any(
                            ex["category"] == "preserved_math_or_control" for ex in per_doc_samples[did]
                        ):
                            per_doc_samples[did].append(
                                {
                                    "page_id": pid,
                                    "category": "preserved_math_or_control",
                                    "cleaned_span": [q0, q1],
                                    "recovered_original_span": [rec_o0, rec_o1],
                                    "cleaned_excerpt": ctext[q0:q1],
                                    "original_excerpt": otext[rec_o0:rec_o1],
                                }
                            )
                    break

    for did in sorted(seen_doc_ids):
        if not per_doc_samples[did] and did in short_unchanged_fallbacks:
            pid, smap, ctext, otext, c0, c1 = short_unchanged_fallbacks[did]
            q0 = c0
            q1 = min(c1, c0 + 40)
            rec_o0, rec_o1 = recover_original_span(smap, q0, q1)
            clean_sub = ctext[q0:q1]
            orig_sub = otext[rec_o0:rec_o1]
            if clean_sub != orig_sub:
                errors.append(f"Unchanged span mismatch on {pid} [{q0}:{q1}].")
            category_counts["unchanged_span"] += 1
            per_doc_samples[did].append(
                {
                    "page_id": pid,
                    "category": "unchanged_span",
                    "cleaned_span": [q0, q1],
                    "recovered_original_span": [rec_o0, rec_o1],
                    "cleaned_excerpt": clean_sub[:60],
                    "original_excerpt": orig_sub[:60],
                }
            )

    missing_docs = sorted(did for did in seen_doc_ids if not per_doc_samples[did])
    if missing_docs:
        errors.append(f"Evidence recovery missing sample coverage for doc(s): {missing_docs}")

    return {
        "passed": len(errors) == 0 and len(per_doc_samples) > 0,
        "documents_covered": len(per_doc_samples),
        "category_verified_counts": category_counts,
        "representative_samples_by_document": dict(sorted(per_doc_samples.items())),
        "errors": errors,
    }


def validate_end_to_end_pipeline(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    document_manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    baseline_path: Path | None = DEFAULT_BASELINE_PATH,
    extracted_pages_path: Path = DEFAULT_EXTRACTED_PAGES_PATH,
    extraction_manifest_path: Path = DEFAULT_EXTRACTION_MANIFEST_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    preprocessed_pages_path: Path = DEFAULT_PREPROCESSED_PAGES_PATH,
    preprocessing_manifest_path: Path = DEFAULT_PREPROCESSING_MANIFEST_PATH,
    quality_report_path: Path = DEFAULT_QUALITY_REPORT_PATH,
    workspace_root: Path | None = None,
    automated_test_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full cross-stage M01 -> M02-B -> M02-C read-only integration validation."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    all_errors: list[str] = []
    all_warnings: list[str] = []

    raw_stage = validate_raw_to_manifest_stage(
        raw_dir=raw_dir,
        document_manifest_path=document_manifest_path,
        baseline_path=baseline_path,
        workspace_root=workspace_resolved,
    )
    all_errors.extend(raw_stage["errors"])
    all_warnings.extend(raw_stage["warnings"])

    if not raw_stage["documents_by_id"]:
        return {
            "data_preparation_schema_version": DATA_READINESS_SCHEMA_VERSION,
            "generated_at_utc": _utc_now_iso(),
            "readiness_status": READINESS_STATUS_NOT_READY,
            "chunking_ready": False,
            "errors": all_errors,
            "warnings": all_warnings,
            "stage_results": {"raw_to_document_manifest": {"passed": False, "errors": raw_stage["errors"]}},
        }

    ext_stage = validate_manifest_to_extraction_stage(
        docs_by_id=raw_stage["documents_by_id"],
        document_manifest_sha256=raw_stage["document_manifest_sha256"],
        extracted_pages_path=extracted_pages_path,
        extraction_manifest_path=extraction_manifest_path,
        document_manifest_path=document_manifest_path,
        workspace_root=workspace_resolved,
    )
    all_errors.extend(ext_stage["errors"])

    prep_stage = validate_extraction_to_preprocessing_stage(
        docs_by_id=raw_stage["documents_by_id"],
        extracted_page_index=ext_stage.get("extracted_page_index", {}),
        extraction_manifest_sha256=ext_stage.get("extraction_manifest_sha256", ""),
        extracted_pages_sha256=ext_stage.get("extracted_pages_sha256", ""),
        document_manifest_sha256=raw_stage["document_manifest_sha256"],
        baseline_sha256=raw_stage.get("frozen_corpus_baseline_sha256"),
        config_path=config_path,
        extracted_pages_path=extracted_pages_path,
        extraction_manifest_path=extraction_manifest_path,
        document_manifest_path=document_manifest_path,
        preprocessed_pages_path=preprocessed_pages_path,
        preprocessing_manifest_path=preprocessing_manifest_path,
        quality_report_path=quality_report_path,
        workspace_root=workspace_resolved,
    )
    all_errors.extend(prep_stage["errors"])
    all_warnings.extend(prep_stage.get("warnings", []))

    evidence_res: dict[str, Any]
    if ext_stage.get("page_count", 0) > 0 and prep_stage.get("processed_page_count", 0) > 0 and not all_errors:
        evidence_res = verify_representative_evidence_recovery(
            extracted_pages_path=extracted_pages_path,
            preprocessed_pages_path=preprocessed_pages_path,
            workspace_root=workspace_resolved,
        )
        all_errors.extend(evidence_res["errors"])
    else:
        evidence_res = {
            "passed": False,
            "documents_covered": 0,
            "category_verified_counts": {},
            "representative_samples_by_document": {},
            "errors": ["Skipped evidence recovery due to upstream validation failures."],
        }

    if ext_stage.get("page_count") != prep_stage.get("processed_page_count"):
        all_errors.append(
            f"Extracted page count ({ext_stage.get('page_count')}) does not equal preprocessed page count ({prep_stage.get('processed_page_count')})."
        )

    chunking_ready = len(all_errors) == 0
    doc_manifest = raw_stage["document_manifest"]

    provenance_review = [
        {
            "document_id": d["document_id"],
            "filename": d["filename"],
            "title": d.get("title"),
            "title_verification_status": d.get("title_verification_status"),
            "publication_identifier": d.get("publication_identifier"),
            "source_url": d.get("source_url"),
            "source_verification_status": d.get("source_verification_status"),
            "license_status": d.get("license_status"),
        }
        for d in doc_manifest.get("documents", [])
    ]

    report: dict[str, Any] = {
        "data_preparation_schema_version": DATA_READINESS_SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "readiness_status": READINESS_STATUS_READY if chunking_ready else READINESS_STATUS_NOT_READY,
        "chunking_ready": chunking_ready,
        "source_corpus_identity": {
            "corpus_directory": doc_manifest.get("corpus_directory"),
            "document_count": raw_stage["document_count"],
            "total_size_bytes": raw_stage["total_size_bytes"],
            "frozen_baseline_status": raw_stage.get("frozen_baseline_status"),
        },
        "input_artifact_fingerprints": {
            "frozen_corpus_baseline_sha256": raw_stage.get("frozen_corpus_baseline_sha256"),
            "document_manifest_sha256": raw_stage.get("document_manifest_sha256"),
            "extracted_pages_jsonl_sha256": ext_stage.get("extracted_pages_sha256"),
            "extraction_manifest_sha256": ext_stage.get("extraction_manifest_sha256"),
            "preprocessing_config_sha256": prep_stage.get("preprocessing_config_sha256"),
            "preprocessed_pages_jsonl_sha256": prep_stage.get("preprocessed_pages_sha256"),
            "preprocessing_manifest_sha256": prep_stage.get("preprocessing_manifest_sha256"),
            "text_quality_report_sha256": prep_stage.get("text_quality_report_sha256"),
        },
        "counts": {
            "raw_pdf_count": raw_stage["document_count"],
            "extracted_document_count": ext_stage.get("document_count", 0),
            "preprocessed_document_count": len(raw_stage["documents_by_id"]),
            "extracted_page_count": ext_stage.get("page_count", 0),
            "preprocessed_page_count": prep_stage.get("processed_page_count", 0),
            "pages_with_quality_warnings_count": prep_stage.get("pages_with_quality_warnings_count", 0),
            "unresolved_quality_warnings_count": prep_stage.get("unresolved_quality_warnings_count", 0),
        },
        "text_statistics": prep_stage.get("before_after_statistics", {}),
        "transformation_totals": prep_stage.get("transformation_totals", {}),
        "integration_validation_results": {
            "raw_to_document_manifest_passed": raw_stage["passed"],
            "document_manifest_to_extraction_passed": ext_stage["passed"],
            "extraction_to_preprocessing_passed": prep_stage["passed"],
            "errors": all_errors,
            "warnings": all_warnings,
        },
        "evidence_mapping_validation": {
            "structural_mapping_stats": prep_stage.get("mapping_validation", {}),
            "representative_recovery_passed": evidence_res["passed"],
            "documents_covered": evidence_res["documents_covered"],
            "category_verified_counts": evidence_res["category_verified_counts"],
            "representative_samples_by_document": evidence_res["representative_samples_by_document"],
        },
        "quality_warnings": {
            "unresolved_quality_warnings_count": prep_stage.get("unresolved_quality_warnings_count", 0),
            "warning_page_ids": prep_stage.get("warning_page_ids", []),
            "unresolved_quality_warnings": prep_stage.get("text_quality_report", {}).get(
                "unresolved_quality_warnings", []
            ),
        },
        "known_limitations": prep_stage.get("preprocessing_manifest", {}).get("known_limitations", [])
        + [
            "PUA UI-icon replacement mapping in preprocessing_config.json is global by config key rather than producer-scoped; verified safe on current 10-corpus PDFs (Glossary only) but must be producer-scoped if new PDFs are ever added.",
            "Linear plain-text PDF extraction preserves multi-column flow sequentially without spatial bounding-box reconstruction for nested formulas or tables.",
        ],
        "automated_test_results": automated_test_results
        or {"status": "NOT_PROVIDED_IN_REPORT_CALL"},
        "pending_external_data_usage_and_licensing_checks": {
            "all_licenses_verified": False,
            "external_api_transmission_approved": False,
            "redistribution_permitted": False,
            "policy_note": (
                "Local processing readiness validates technical data integrity only and does NOT grant copyright, "
                "redistribution, or external LLM/embedding upload permission."
            ),
            "document_provenance_audit": provenance_review,
        },
        "m03_handoff_contract": {
            "approved_preprocessed_pages_path": prep_stage.get("preprocessed_pages_relative_path"),
            "approved_preprocessed_pages_sha256": prep_stage.get("preprocessed_pages_sha256"),
            "approved_preprocessing_manifest_path": prep_stage.get("preprocessing_manifest_relative_path"),
            "approved_preprocessing_manifest_sha256": prep_stage.get("preprocessing_manifest_sha256"),
            "page_id_format": "{document_id}_p{page_number:04d}",
            "page_number_basis": "1_based_physical_pdf_page_index",
            "cleaned_text_field": "cleaned_text",
            "offset_convention": "zero_based_half_open_unicode_code_point_offsets",
            "evidence_mapping_field": "span_mapping",
            "quality_warning_rule": "Carry unresolved quality_warnings and preprocessing_status forward cleanly; never strip warnings silently.",
            "corpus_immutability_rule": "Chunkers must verify preprocessed_pages_jsonl_sha256 before reading and treat data/raw/, M01, M02-B, and M02-C artifacts as read-only.",
        },
    }
    return report


def _is_recognized_data_readiness_report(candidate: Path) -> bool:
    required = {
        "data_preparation_schema_version",
        "source_corpus_identity",
        "input_artifact_fingerprints",
        "chunking_ready",
    }
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and required.issubset(data.keys())


def resolve_safe_readiness_report_path(
    output_path: Path,
    *,
    approved_reports_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Validate safe workspace-local report output path under ``reports/``."""
    try:
        workspace_resolved = _resolve_workspace_root(workspace_root)
    except PathSecurityError as exc:
        raise PipelineValidationError(str(exc)) from exc
    effective_approved = (
        workspace_resolved / DEFAULT_APPROVED_REPORTS_DIR
        if approved_reports_dir is None
        else Path(approved_reports_dir)
    )
    if _is_link_or_reparse_point(effective_approved):
        raise PipelineValidationError(
            f"Approved reports directory '{effective_approved.name}' cannot be a link or reparse point."
        )
    approved_resolved = effective_approved.resolve(strict=False)
    if not approved_resolved.is_relative_to(workspace_resolved):
        raise PipelineValidationError("Approved reports directory must reside inside workspace.")

    raw_resolved = (workspace_resolved / DEFAULT_RAW_DIR).resolve(strict=False)
    processed_resolved = (workspace_resolved / "data" / "processed").resolve(strict=False)
    if approved_resolved.is_relative_to(raw_resolved) or raw_resolved.is_relative_to(approved_resolved):
        raise PipelineValidationError("Approved reports directory cannot overlap with data/raw/.")

    candidate = Path(output_path)
    if not candidate.name or candidate.suffix.lower() != ".json" or not candidate.stem:
        raise PipelineValidationError(
            f"Readiness report filename must end with '.json', got '{candidate.name}'."
        )
    if candidate.name in PROTECTED_REPORT_EXACT_FILENAMES:
        raise PipelineValidationError(
            f"Refusing to write readiness report to protected project file '{candidate.name}'."
        )

    lexical_abs = (
        Path(os.path.abspath(candidate))
        if candidate.is_absolute()
        else Path(os.path.abspath(workspace_resolved / candidate))
    )
    if _is_link_or_reparse_point(lexical_abs):
        raise PipelineValidationError(
            f"Readiness report target '{candidate.name}' cannot be a link or reparse point."
        )
    for parent in lexical_abs.parents:
        if parent == workspace_resolved:
            break
        if _is_link_or_reparse_point(parent):
            raise PipelineValidationError(
                f"Readiness report path traverses link/reparse point at '{parent.name}'."
            )

    resolved = (
        candidate if candidate.is_absolute() else workspace_resolved / candidate
    ).resolve(strict=False)
    if not resolved.is_relative_to(workspace_resolved):
        raise PipelineValidationError("Readiness report output escapes project workspace.")
    if resolved.is_relative_to(raw_resolved) or resolved.is_relative_to(processed_resolved):
        raise PipelineValidationError(
            "Refusing to write readiness report inside data/raw/ or data/processed/."
        )
    if not resolved.is_relative_to(approved_resolved) or resolved == approved_resolved:
        raise PipelineValidationError(
            f"Readiness report path must be a JSON file inside '{approved_resolved.name}'."
        )

    if resolved.exists():
        if _is_link_or_reparse_point(resolved) or not resolved.is_file():
            raise PipelineValidationError("Refusing to overwrite non-regular report destination.")
        if not _is_recognized_data_readiness_report(resolved):
            raise PipelineValidationError(
                f"Refusing to overwrite unrelated existing file '{resolved.name}'."
            )
        if not overwrite:
            raise FileExistsError(
                f"Readiness report already exists and will not be overwritten silently: {resolved.name}"
            )
    return resolved


def write_data_readiness_report(
    report: dict[str, Any],
    output_path: Path = DEFAULT_DATA_READINESS_REPORT_PATH,
    *,
    approved_reports_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
    allow_not_ready: bool = False,
) -> Path:
    """Safely and atomically write ``M02_DATA_READINESS_REPORT.json`` after gate checks."""
    if not report.get("chunking_ready", False) and not allow_not_ready:
        raise PipelineValidationError(
            "Refusing to publish readiness report while chunking_ready is False."
        )
    if report.get("chunking_ready", False) and report.get("readiness_status") != READINESS_STATUS_READY:
        raise PipelineValidationError("Inconsistent chunking_ready=True with non-READY status.")

    res_target = resolve_safe_readiness_report_path(
        output_path,
        approved_reports_dir=approved_reports_dir,
        workspace_root=workspace_root,
        overwrite=overwrite,
    )
    try:
        return _atomic_write_json(report, res_target)
    except OSError as exc:
        raise PipelineValidationError(
            f"Failed to write readiness report atomically ({type(exc).__name__}): {exc}"
        ) from exc


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for M02-D cross-stage integration validation and readiness report export."""
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m app.preprocessing.pipeline_validator",
        description="Run read-only end-to-end M01->M02-B->M02-C integration validation.",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--document-manifest", type=Path, default=DEFAULT_DOCUMENT_MANIFEST_PATH)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--extracted-pages", type=Path, default=DEFAULT_EXTRACTED_PAGES_PATH)
    parser.add_argument("--extraction-manifest", type=Path, default=DEFAULT_EXTRACTION_MANIFEST_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--preprocessed-pages", type=Path, default=DEFAULT_PREPROCESSED_PAGES_PATH)
    parser.add_argument("--preprocessing-manifest", type=Path, default=DEFAULT_PREPROCESSING_MANIFEST_PATH)
    parser.add_argument("--quality-report", type=Path, default=DEFAULT_QUALITY_REPORT_PATH)
    parser.add_argument("--workspace-root", type=Path, default=None)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--report-output", type=Path, default=DEFAULT_DATA_READINESS_REPORT_PATH)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-not-ready", action="store_true")
    parser.add_argument("--test-summary-json", type=str, default=None)
    args = parser.parse_args(argv)

    test_info = json.loads(args.test_summary_json) if args.test_summary_json else None
    report = validate_end_to_end_pipeline(
        raw_dir=args.raw_dir,
        document_manifest_path=args.document_manifest,
        baseline_path=None if args.no_baseline else args.baseline,
        extracted_pages_path=args.extracted_pages,
        extraction_manifest_path=args.extraction_manifest,
        config_path=args.config,
        preprocessed_pages_path=args.preprocessed_pages,
        preprocessing_manifest_path=args.preprocessing_manifest,
        quality_report_path=args.quality_report,
        workspace_root=args.workspace_root,
        automated_test_results=test_info,
    )

    if args.write_report:
        try:
            written = write_data_readiness_report(
                report,
                args.report_output,
                approved_reports_dir=args.reports_dir,
                workspace_root=args.workspace_root,
                overwrite=args.overwrite,
                allow_not_ready=args.allow_not_ready,
            )
            print(f"WROTE_READINESS_REPORT: {written.name}")
        except (PipelineValidationError, PathSecurityError, FileExistsError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    print(
        json.dumps(
            {
                "readiness_status": report["readiness_status"],
                "chunking_ready": report["chunking_ready"],
                "counts": report["counts"],
                "integration_validation_results": report["integration_validation_results"],
                "evidence_recovery_passed": report["evidence_mapping_validation"][
                    "representative_recovery_passed"
                ],
                "evidence_documents_covered": report["evidence_mapping_validation"][
                    "documents_covered"
                ],
                "evidence_category_counts": report["evidence_mapping_validation"][
                    "category_verified_counts"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["chunking_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
