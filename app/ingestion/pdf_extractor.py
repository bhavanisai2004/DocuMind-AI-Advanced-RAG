"""Sequential, provenance-preserving page-level PDF text extraction for DocuMind AI.

This module implements M02-B: deterministic, low-memory, sequential text extraction
across verified PDF documents using ``pypdf``.

Key design invariants:
- Preserve exact page text returned by ``pypdf`` without cleaning, stripping, or chunking.
- Bind every extracted page to M01 document provenance (``document_id``, ``source_sha256``,
  portable ``relative_path``, and 1-based physical PDF page number).
- Treat embedded PDF metadata strictly as unverified source-provided metadata.
- Enforce bounded resource limits and safe workspace-contained I/O (rejecting ``data/raw/``,
  traversal, symlinks/junctions, and overwriting unrelated files even with ``overwrite=True``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import pypdf
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.ingestion.document_validator import (
    DEFAULT_BASELINE_PATH as VALIDATOR_DEFAULT_BASELINE_PATH,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MANIFEST_FILENAME,
    PathSecurityError,
    SHA256_HEX_PATTERN,
    _atomic_write_json,
    _is_link_or_reparse_point,
    _is_non_bool_int,
    _is_portable_relative_path,
    calculate_sha256,
    resolve_safe_path,
    verify_against_frozen_baseline,
)

EXTRACTION_SCHEMA_VERSION = "1.0.0"
DEFAULT_EXTRACTION_MODE = "plain"

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_DOCUMENT_MANIFEST_PATH = Path("data/processed") / DEFAULT_MANIFEST_FILENAME
DEFAULT_BASELINE_PATH = VALIDATOR_DEFAULT_BASELINE_PATH
DEFAULT_APPROVED_EXTRACTED_DIR = Path("data/processed/extracted")
DEFAULT_PAGES_JSONL_FILENAME = "extracted_pages.jsonl"
DEFAULT_EXTRACTION_MANIFEST_FILENAME = "extraction_manifest.json"
DEFAULT_PAGES_JSONL_PATH = DEFAULT_APPROVED_EXTRACTED_DIR / DEFAULT_PAGES_JSONL_FILENAME
DEFAULT_EXTRACTION_MANIFEST_PATH = (
    DEFAULT_APPROVED_EXTRACTED_DIR / DEFAULT_EXTRACTION_MANIFEST_FILENAME
)

PAGE_STATUS_EXTRACTED = "EXTRACTED"
PAGE_STATUS_EMPTY_OR_WHITESPACE = "EMPTY_OR_WHITESPACE"
PAGE_STATUS_FAILED = "PAGE_EXTRACTION_FAILED"
VALID_PAGE_STATUSES = frozenset(
    {
        PAGE_STATUS_EXTRACTED,
        PAGE_STATUS_EMPTY_OR_WHITESPACE,
        PAGE_STATUS_FAILED,
    }
)

DOC_STATUS_EXTRACTED = "EXTRACTED"
DOC_STATUS_EXTRACTED_WITH_EMPTY_PAGES = "EXTRACTED_WITH_EMPTY_PAGES"
DOC_STATUS_PARTIAL_PAGE_FAILURES = "PARTIAL_PAGE_FAILURES"
DOC_STATUS_ENCRYPTED_OR_UNSUPPORTED = "ENCRYPTED_OR_UNSUPPORTED"
DOC_STATUS_PARSING_FAILED = "DOCUMENT_PARSING_FAILED"
DOC_STATUS_SOURCE_INTEGRITY_MISMATCH = "SOURCE_INTEGRITY_MISMATCH"
DOC_STATUS_RESOURCE_LIMIT_EXCEEDED = "RESOURCE_LIMIT_EXCEEDED"

CORPUS_STATUS_EXTRACTED_OK = "EXTRACTED_OK"
CORPUS_STATUS_EXTRACTED_WITH_WARNINGS = "EXTRACTED_WITH_WARNINGS"
CORPUS_STATUS_PARTIALLY_EXTRACTED = "PARTIALLY_EXTRACTED"
CORPUS_STATUS_FAILED = "EXTRACTION_FAILED"

ARTIFACT_STATUS_VERIFIED = "VERIFIED"
ARTIFACT_STATUS_NOT_READY = "NOT_READY"

PROTECTED_EXACT_FILENAMES = frozenset(
    {
        "document_manifest.json",
        "frozen_corpus_baseline.json",
    }
)

EMBEDDED_METADATA_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("/Title", "title"),
    ("/Author", "author"),
    ("/Subject", "subject"),
    ("/Keywords", "keywords"),
    ("/Creator", "creator"),
    ("/Producer", "producer"),
    ("/CreationDate", "creation_date"),
    ("/ModDate", "mod_date"),
)

MAX_METADATA_VALUE_CHARS = 512


class ExtractionError(RuntimeError):
    """Raised when extraction preconditions or processing fail unrecoverably."""


class ExtractionWriteError(ValueError):
    """Raised when extraction output paths or artifact publication fail safety checks."""


@dataclass(frozen=True)
class ExtractionLimits:
    """Bounded operational resource limits suited for modest local hardware."""

    max_file_size_bytes: int = 50 * 1024 * 1024  # 50 MiB per PDF
    max_pages_per_document: int = 1000
    max_total_pages: int = 5000
    max_page_chars: int = 1_000_000

    def __post_init__(self) -> None:
        for field_name in (
            "max_file_size_bytes",
            "max_pages_per_document",
            "max_total_pages",
            "max_page_chars",
        ):
            value = getattr(self, field_name)
            if not _is_non_bool_int(value) or value <= 0:
                raise ValueError(
                    f"Extraction limit '{field_name}' must be a positive integer, got {value!r}."
                )

    def to_dict(self) -> dict[str, int]:
        """Serialize resource limits into a JSON-compatible dictionary."""
        return {
            "max_file_size_bytes": self.max_file_size_bytes,
            "max_pages_per_document": self.max_pages_per_document,
            "max_total_pages": self.max_total_pages,
            "max_page_chars": self.max_page_chars,
        }


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _configure_utf8_streams() -> None:
    """Configure UTF-8 console output without failing on Windows cp1252 terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _resolve_workspace_root(workspace_root: Path | None = None) -> Path:
    """Resolve the active workspace root directory safely."""
    base = Path.cwd() if workspace_root is None else Path(workspace_root)
    if _is_link_or_reparse_point(base):
        raise PathSecurityError(
            f"Workspace root '{base.name}' cannot be a symbolic link or reparse point."
        )
    return base.resolve(strict=False)


def _resolve_inside_workspace(
    candidate_path: Path,
    workspace_root: Path,
    *,
    label: str,
) -> Path:
    """Resolve `candidate_path` and verify it stays strictly within `workspace_root` without links."""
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
            f"Unable to safely resolve {label} path '{candidate.name}' due to path loop."
        ) from exc

    if not resolved.is_relative_to(workspace_root):
        raise PathSecurityError(
            f"{label} path '{candidate.name}' escapes the project workspace."
        )
    return resolved


def _safe_workspace_relative_posix(path: Path, workspace_root: Path) -> str:
    """Return a clean POSIX path relative to `workspace_root` (never an absolute host path)."""
    try:
        return path.resolve(strict=False).relative_to(workspace_root).as_posix()
    except ValueError:
        return path.name


def generate_page_id(document_id: str, page_number: int) -> str:
    """Generate a deterministic, collision-resistant page identifier.

    Page numbers use 1-based physical PDF page order (for example ``p0001``).
    Because M01 ``document_id`` values are unique within a corpus manifest,
    ``{document_id}_p{page_number:04d}`` guarantees unique, sortable page IDs.
    """
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")
    if not _is_non_bool_int(page_number) or page_number < 1:
        raise ValueError(
            f"page_number must be an integer >= 1 (1-based physical index), got {page_number!r}."
        )
    return f"{document_id}_p{page_number:04d}"


def _sanitize_metadata_value(value: Any) -> str | None:
    """Convert raw embedded PDF metadata values into bounded plain strings."""
    if value is None:
        return None
    text = str(value).replace("\x00", "").strip()
    if not text:
        return None
    if len(text) > MAX_METADATA_VALUE_CHARS:
        return text[:MAX_METADATA_VALUE_CHARS] + "...[truncated]"
    return text


def extract_embedded_pdf_metadata(reader: PdfReader) -> dict[str, Any]:
    """Read embedded PDF document metadata, explicitly tagged as unverified provenance.

    Embedded metadata originates from the PDF creator/exporter and can be missing,
    outdated, or misleading. Downstream steps must never treat it as authoritative
    document identity or licensing information.
    """
    fields: dict[str, str | None] = {}
    warnings: list[str] = []

    try:
        raw_metadata = reader.metadata
    except (PyPdfError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return {
            "authority": "UNVERIFIED_EMBEDDED_METADATA",
            "authoritative": False,
            "metadata_present": False,
            "fields": {},
            "warnings": [
                f"Embedded PDF metadata could not be read cleanly ({type(exc).__name__})."
            ],
        }

    if raw_metadata is None:
        return {
            "authority": "UNVERIFIED_EMBEDDED_METADATA",
            "authoritative": False,
            "metadata_present": False,
            "fields": {},
            "warnings": ["No embedded PDF metadata dictionary present."],
        }

    for pdf_key, clean_key in EMBEDDED_METADATA_KEY_MAP:
        try:
            raw_value = raw_metadata.get(pdf_key)
        except (PyPdfError, KeyError, TypeError, ValueError):
            raw_value = None
        cleaned = _sanitize_metadata_value(raw_value)
        if cleaned is not None:
            fields[clean_key] = cleaned

    if not fields:
        warnings.append("Embedded PDF metadata dictionary contained no populated standard fields.")

    return {
        "authority": "UNVERIFIED_EMBEDDED_METADATA",
        "authoritative": False,
        "metadata_present": bool(fields),
        "fields": fields,
        "warnings": warnings,
    }


def load_and_validate_document_manifest(
    manifest_path: Path,
    workspace_root: Path | None = None,
) -> tuple[dict[str, Any], str, Path]:
    """Safely load and validate the structural shape of M01 ``document_manifest.json``.

    Returns ``(manifest_dict, manifest_sha256, resolved_manifest_path)``.
    """
    effective_root = _resolve_workspace_root(workspace_root)
    resolved_manifest = _resolve_inside_workspace(
        manifest_path,
        effective_root,
        label="Document manifest",
    )
    if not resolved_manifest.exists():
        raise FileNotFoundError(
            f"Document manifest not found: {resolved_manifest.name}"
        )
    if _is_link_or_reparse_point(resolved_manifest) or not resolved_manifest.is_file():
        raise PathSecurityError(
            f"Document manifest must be a regular file without symbolic links: {resolved_manifest.name}"
        )

    try:
        manifest_sha256 = calculate_sha256(resolved_manifest, chunk_size=DEFAULT_CHUNK_SIZE)
        manifest_data = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ExtractionError(
            f"Failed to read valid UTF-8 JSON document manifest ({type(exc).__name__}): {exc}"
        ) from exc

    if not isinstance(manifest_data, dict):
        raise ExtractionError("Document manifest JSON root must be an object.")

    required_keys = (
        "schema_version",
        "corpus_directory",
        "document_count",
        "total_size_bytes",
        "corpus_preliminary_ready",
        "documents",
    )
    missing_keys = [key for key in required_keys if key not in manifest_data]
    if missing_keys:
        raise ExtractionError(
            f"Document manifest is missing required keys: {', '.join(missing_keys)}"
        )

    docs = manifest_data.get("documents")
    if not isinstance(docs, list):
        raise ExtractionError("Document manifest field 'documents' must be a list.")

    doc_count = manifest_data.get("document_count")
    if not _is_non_bool_int(doc_count) or doc_count != len(docs):
        raise ExtractionError(
            "Document manifest 'document_count' must equal len(documents)."
        )

    seen_ids: set[str] = set()
    for idx, doc in enumerate(docs):
        if not isinstance(doc, dict):
            raise ExtractionError(f"Manifest entry documents[{idx}] must be an object.")
        doc_id = doc.get("document_id")
        filename = doc.get("filename")
        rel_path = doc.get("relative_path")
        sha256_hex = doc.get("sha256")
        size_bytes = doc.get("size_bytes")

        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ExtractionError(f"Manifest entry documents[{idx}] has invalid document_id.")
        if doc_id in seen_ids:
            raise ExtractionError(f"Manifest contains duplicate document_id '{doc_id}'.")
        seen_ids.add(doc_id)

        if not isinstance(filename, str) or not filename.strip():
            raise ExtractionError(f"Manifest entry documents[{idx}] has invalid filename.")
        if not _is_portable_relative_path(rel_path):
            raise ExtractionError(
                f"Manifest entry documents[{idx}] has unsafe or non-portable relative_path."
            )
        if not isinstance(sha256_hex, str) or not SHA256_HEX_PATTERN.match(sha256_hex):
            raise ExtractionError(
                f"Manifest entry documents[{idx}] has invalid sha256 digest."
            )
        if not _is_non_bool_int(size_bytes) or size_bytes < 0:
            raise ExtractionError(
                f"Manifest entry documents[{idx}] has invalid size_bytes."
            )

    return manifest_data, manifest_sha256, resolved_manifest


def verify_corpus_readiness_for_extraction(
    manifest: dict[str, Any],
    *,
    baseline_path: Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Check whether the M01 manifest and optional frozen baseline permit extraction."""
    errors: list[str] = []
    warnings: list[str] = []

    if manifest.get("document_count", 0) == 0:
        errors.append("Document manifest contains zero documents to extract.")
    if manifest.get("corpus_preliminary_ready") is not True:
        errors.append("Document manifest does not report corpus_preliminary_ready=true.")

    unexpected_entries = manifest.get("unexpected_entries", [])
    if isinstance(unexpected_entries, list) and unexpected_entries:
        errors.append(
            f"Document manifest reports {len(unexpected_entries)} unexpected entries in corpus directory."
        )

    for doc in manifest.get("documents", []):
        if doc.get("validation_status") != "PASSED_PRELIMINARY":
            errors.append(
                f"Document '{doc.get('document_id')}' validation_status is "
                f"'{doc.get('validation_status')}', expected 'PASSED_PRELIMINARY'."
            )

    dup_summary = manifest.get("duplicate_summary")
    if isinstance(dup_summary, dict) and dup_summary.get("exact_duplicate_group_count", 0) > 0:
        warnings.append(
            "Manifest reports duplicate content groups; verify intentional duplicates before downstream indexing."
        )

    baseline_report: dict[str, Any] | None = None
    if baseline_path is not None:
        effective_root = _resolve_workspace_root(workspace_root)
        try:
            resolved_baseline = _resolve_inside_workspace(
                baseline_path,
                effective_root,
                label="Frozen corpus baseline",
            )
        except PathSecurityError as exc:
            errors.append(str(exc))
        else:
            baseline_report = verify_against_frozen_baseline(manifest, resolved_baseline)
            if not baseline_report.get("benchmark_corpus_ready", False):
                baseline_errors = baseline_report.get("errors", [])
                detail = "; ".join(baseline_errors) if baseline_errors else baseline_report.get("baseline_status")
                errors.append(f"Frozen baseline verification failed: {detail}")

    return {
        "ready": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "baseline_checked": baseline_path is not None,
        "baseline_report": baseline_report,
    }


def _is_recognized_pages_jsonl_file(candidate: Path) -> bool:
    """Return True only if an existing `.jsonl` file is a recognized DocuMind page JSONL file."""
    required_keys = {
        "extraction_schema_version",
        "page_id",
        "document_id",
        "page_number",
        "page_status",
    }
    saw_record = False
    try:
        with candidate.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict) or not required_keys.issubset(obj.keys()):
                    return False
                saw_record = True
                if line_no >= 25:
                    # Validate a bounded prefix sample quickly before streaming overwrite.
                    break
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return saw_record


def _is_recognized_extraction_manifest_file(candidate: Path) -> bool:
    """Return True only if an existing `.json` file is a recognized DocuMind extraction manifest."""
    required_keys = {
        "extraction_schema_version",
        "corpus_manifest_sha256",
        "outputs",
        "summary",
        "documents",
    }
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and required_keys.issubset(data.keys())


def _resolve_single_output_file(
    target_path: Path,
    *,
    expected_suffix: str,
    approved_resolved: Path,
    raw_resolved: Path,
    workspace_resolved: Path,
    overwrite: bool,
    recognized_checker: Any,
    label: str,
) -> Path:
    """Validate and resolve a single extraction output path safely."""
    candidate = Path(target_path)
    if (
        not candidate.name
        or candidate.suffix.lower() != expected_suffix
        or not candidate.stem
        or (candidate.stem.startswith(".") and len(candidate.stem) <= 1)
    ):
        raise ExtractionWriteError(
            f"{label} output filename must be a valid '{expected_suffix}' file, got '{candidate.name}'."
        )
    if candidate.name in PROTECTED_EXACT_FILENAMES:
        raise ExtractionWriteError(
            f"Refusing to target protected project file '{candidate.name}'."
        )

    lexical_abs = (
        Path(os.path.abspath(candidate))
        if candidate.is_absolute()
        else Path(os.path.abspath(workspace_resolved / candidate))
    )
    if _is_link_or_reparse_point(lexical_abs):
        raise ExtractionWriteError(
            f"{label} output target '{candidate.name}' cannot be a symbolic link, junction, or reparse point."
        )
    for parent in lexical_abs.parents:
        if parent == workspace_resolved:
            break
        if _is_link_or_reparse_point(parent):
            raise ExtractionWriteError(
                f"{label} output traverses a symbolic link, junction, or reparse point at '{parent.name}'."
            )

    try:
        resolved = (
            candidate if candidate.is_absolute() else workspace_resolved / candidate
        ).resolve(strict=False)
    except RuntimeError as exc:
        raise ExtractionWriteError(
            f"Unable to safely resolve {label} output path '{candidate.name}'."
        ) from exc

    if not resolved.is_relative_to(workspace_resolved):
        raise ExtractionWriteError(
            f"{label} output path '{candidate.name}' escapes the project workspace."
        )
    if resolved.is_relative_to(raw_resolved):
        raise ExtractionWriteError(
            f"Refusing to write {label} inside raw documents directory '{raw_resolved.name}'."
        )
    if not resolved.is_relative_to(approved_resolved):
        raise ExtractionWriteError(
            f"{label} output path '{candidate.name}' must reside inside approved directory '{approved_resolved.name}'."
        )
    if resolved == approved_resolved:
        raise ExtractionWriteError(
            f"{label} output path resolves to a directory rather than a file."
        )

    if resolved.exists():
        if _is_link_or_reparse_point(resolved) or not resolved.is_file():
            raise ExtractionWriteError(
                f"Refusing to overwrite non-regular destination '{resolved.name}'."
            )
        if not recognized_checker(resolved):
            raise ExtractionWriteError(
                f"Refusing to overwrite unrelated existing file '{resolved.name}'."
            )
        if not overwrite:
            raise FileExistsError(
                f"{label} output already exists and will not be overwritten silently: {resolved.name}"
            )
    return resolved


def resolve_safe_extraction_output_paths(
    pages_jsonl_path: Path,
    extraction_manifest_path: Path,
    *,
    approved_output_dir: Path | None = None,
    raw_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Validate and resolve both extraction artifact destination paths cleanly."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    effective_approved = (
        workspace_resolved / DEFAULT_APPROVED_EXTRACTED_DIR
        if approved_output_dir is None
        else Path(approved_output_dir)
    )
    effective_raw = (
        workspace_resolved / DEFAULT_RAW_DIR if raw_dir is None else Path(raw_dir)
    )

    if _is_link_or_reparse_point(effective_approved):
        raise ExtractionWriteError(
            f"Approved extraction output directory '{effective_approved.name}' cannot be a link or reparse point."
        )
    if _is_link_or_reparse_point(effective_raw):
        raise ExtractionWriteError(
            f"Raw corpus directory '{effective_raw.name}' cannot be a link or reparse point."
        )

    approved_resolved = effective_approved.resolve(strict=False)
    raw_resolved = effective_raw.resolve(strict=False)

    if not approved_resolved.is_relative_to(workspace_resolved):
        raise ExtractionWriteError(
            "Approved extraction output directory must reside inside the project workspace."
        )
    if approved_resolved.is_relative_to(raw_resolved) or raw_resolved.is_relative_to(
        approved_resolved
    ):
        raise ExtractionWriteError(
            "Approved extraction output directory cannot overlap with raw documents directory."
        )

    resolved_pages = _resolve_single_output_file(
        pages_jsonl_path,
        expected_suffix=".jsonl",
        approved_resolved=approved_resolved,
        raw_resolved=raw_resolved,
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_pages_jsonl_file,
        label="Extracted pages JSONL",
    )
    resolved_manifest = _resolve_single_output_file(
        extraction_manifest_path,
        expected_suffix=".json",
        approved_resolved=approved_resolved,
        raw_resolved=raw_resolved,
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_extraction_manifest_file,
        label="Extraction manifest",
    )

    if resolved_pages == resolved_manifest:
        raise ExtractionWriteError(
            "Pages JSONL and extraction manifest outputs must resolve to distinct files."
        )

    return resolved_pages, resolved_manifest


def _locate_manifest_pdf_path(
    doc_record: dict[str, Any],
    raw_dir_resolved: Path,
    workspace_resolved: Path,
) -> Path:
    """Resolve a manifest document's PDF path strictly inside ``raw_dir_resolved``."""
    rel_path_raw = doc_record["relative_path"]
    filename = doc_record["filename"]

    rel_path = Path(rel_path_raw)
    if not _is_portable_relative_path(rel_path_raw):
        raise PathSecurityError(f"Unsafe relative_path in manifest for '{filename}'.")

    rel_inside_raw: Path | None = None
    try:
        raw_rel = raw_dir_resolved.relative_to(workspace_resolved)
    except ValueError:
        raw_rel = None

    if raw_rel is not None and raw_rel.parts and len(rel_path.parts) > len(raw_rel.parts):
        if tuple(rel_path.parts[: len(raw_rel.parts)]) == raw_rel.parts:
            rel_inside_raw = Path(*rel_path.parts[len(raw_rel.parts) :])

    if rel_inside_raw is None:
        if len(rel_path.parts) >= 2 and rel_path.parts[0] == raw_dir_resolved.name:
            rel_inside_raw = Path(*rel_path.parts[1:])
        elif len(rel_path.parts) == 1:
            rel_inside_raw = rel_path
        elif rel_path.name == filename:
            rel_inside_raw = Path(filename)
        else:
            raise PathSecurityError(
                f"Manifest relative_path '{rel_path_raw}' does not align with '{filename}'."
            )

    candidate = raw_dir_resolved / rel_inside_raw
    resolved = resolve_safe_path(candidate, raw_dir_resolved, project_root=workspace_resolved)
    if resolved.name != filename:
        raise PathSecurityError(
            f"Resolved PDF filename '{resolved.name}' does not match manifest filename '{filename}'."
        )
    return resolved


def extract_pdf_document(
    doc_record: dict[str, Any],
    raw_dir: Path,
    *,
    workspace_root: Path | None = None,
    limits: ExtractionLimits | None = None,
    remaining_total_pages: int | None = None,
    extraction_mode: str = DEFAULT_EXTRACTION_MODE,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract all pages sequentially for a single manifest-verified PDF document.

    Returns ``(document_summary_record, list_of_page_records)``.
    No text cleaning, stripping, or normalization is performed on extracted text.
    """
    effective_limits = ExtractionLimits() if limits is None else limits
    workspace_resolved = _resolve_workspace_root(workspace_root)
    raw_resolved = _resolve_inside_workspace(
        raw_dir,
        workspace_resolved,
        label="Raw corpus directory",
    )

    doc_id = str(doc_record["document_id"])
    filename = str(doc_record["filename"])
    rel_path = str(doc_record["relative_path"])
    expected_sha256 = str(doc_record["sha256"]).lower()
    expected_size = int(doc_record["size_bytes"])

    summary_base: dict[str, Any] = {
        "document_id": doc_id,
        "filename": filename,
        "relative_path": rel_path,
        "source_sha256": expected_sha256,
        "source_size_bytes": expected_size,
        "source_integrity_verified": False,
        "extraction_library": "pypdf",
        "extraction_library_version": pypdf.__version__,
        "extraction_mode": extraction_mode,
        "extraction_status": DOC_STATUS_PARSING_FAILED,
        "page_count": 0,
        "extracted_page_count": 0,
        "empty_or_whitespace_page_count": 0,
        "failed_page_count": 0,
        "recorded_page_records": 0,
        "total_characters": 0,
        "total_non_whitespace_characters": 0,
        "total_words": 0,
        "empty_page_numbers": [],
        "failed_page_numbers": [],
        "embedded_metadata": {
            "authority": "UNVERIFIED_EMBEDDED_METADATA",
            "authoritative": False,
            "metadata_present": False,
            "fields": {},
            "warnings": [],
        },
        "warnings": [],
        "errors": [],
    }

    try:
        resolved_pdf = _locate_manifest_pdf_path(doc_record, raw_resolved, workspace_resolved)
    except (PathSecurityError, OSError) as exc:
        summary_base["extraction_status"] = DOC_STATUS_SOURCE_INTEGRITY_MISMATCH
        summary_base["errors"].append(f"Unsafe or unresolvable input PDF path ({type(exc).__name__}): {exc}")
        return summary_base, []

    try:
        if _is_link_or_reparse_point(resolved_pdf) or not resolved_pdf.exists() or not resolved_pdf.is_file():
            summary_base["extraction_status"] = DOC_STATUS_SOURCE_INTEGRITY_MISMATCH
            summary_base["errors"].append(
                f"Expected source PDF is missing or not a regular file: {filename}"
            )
            return summary_base, []

        actual_size = resolved_pdf.stat().st_size
    except OSError as exc:
        summary_base["extraction_status"] = DOC_STATUS_SOURCE_INTEGRITY_MISMATCH
        summary_base["errors"].append(f"Unable to stat source PDF ({type(exc).__name__}): {exc}")
        return summary_base, []

    if actual_size > effective_limits.max_file_size_bytes:
        summary_base["extraction_status"] = DOC_STATUS_RESOURCE_LIMIT_EXCEEDED
        summary_base["errors"].append(
            f"File size {actual_size} bytes exceeds max_file_size_bytes={effective_limits.max_file_size_bytes}."
        )
        return summary_base, []

    if actual_size != expected_size:
        summary_base["extraction_status"] = DOC_STATUS_SOURCE_INTEGRITY_MISMATCH
        summary_base["errors"].append(
            f"Source byte size mismatch: expected {expected_size}, observed {actual_size}."
        )
        return summary_base, []

    try:
        actual_sha256 = calculate_sha256(resolved_pdf, chunk_size=DEFAULT_CHUNK_SIZE).lower()
    except OSError as exc:
        summary_base["extraction_status"] = DOC_STATUS_SOURCE_INTEGRITY_MISMATCH
        summary_base["errors"].append(f"Unable to hash source PDF ({type(exc).__name__}): {exc}")
        return summary_base, []

    if actual_sha256 != expected_sha256:
        summary_base["extraction_status"] = DOC_STATUS_SOURCE_INTEGRITY_MISMATCH
        summary_base["errors"].append(
            f"Source SHA-256 mismatch: expected {expected_sha256}, observed {actual_sha256}."
        )
        return summary_base, []

    summary_base["source_integrity_verified"] = True

    page_records: list[dict[str, Any]] = []
    reader: PdfReader | None = None
    try:
        with resolved_pdf.open("rb") as pdf_stream:
            reader = PdfReader(pdf_stream, strict=False)

            if getattr(reader, "is_encrypted", False):
                summary_base["extraction_status"] = DOC_STATUS_ENCRYPTED_OR_UNSUPPORTED
                summary_base["embedded_metadata"]["warnings"].append(
                    "Encrypted PDF detected; decryption/password bypass is intentionally not attempted."
                )
                summary_base["errors"].append(
                    "PDF is encrypted or password-protected; text extraction skipped without bypass."
                )
                return summary_base, []

            summary_base["embedded_metadata"] = extract_embedded_pdf_metadata(reader)
            pages = reader.pages
            page_count = len(pages)
            summary_base["page_count"] = page_count

            if page_count <= 0:
                summary_base["extraction_status"] = DOC_STATUS_PARSING_FAILED
                summary_base["errors"].append("PDF parsed with 0 pages.")
                return summary_base, []

            if page_count > effective_limits.max_pages_per_document:
                summary_base["extraction_status"] = DOC_STATUS_RESOURCE_LIMIT_EXCEEDED
                summary_base["errors"].append(
                    f"Page count {page_count} exceeds max_pages_per_document={effective_limits.max_pages_per_document}."
                )
                return summary_base, []

            if remaining_total_pages is not None and page_count > remaining_total_pages:
                summary_base["extraction_status"] = DOC_STATUS_RESOURCE_LIMIT_EXCEEDED
                summary_base["errors"].append(
                    f"Page count {page_count} exceeds remaining corpus page budget ({remaining_total_pages})."
                )
                return summary_base, []

            for page_number, page in enumerate(pages, start=1):
                page_id = generate_page_id(doc_id, page_number)
                raw_text = ""
                page_error: str | None = None
                page_status = PAGE_STATUS_EXTRACTED

                try:
                    extracted = page.extract_text(extraction_mode=extraction_mode)
                    raw_text = "" if extracted is None else str(extracted)
                except (
                    PyPdfError,
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    RecursionError,
                    RuntimeError,
                    MemoryError,
                ) as exc:
                    page_status = PAGE_STATUS_FAILED
                    page_error = f"{type(exc).__name__}: {exc}"
                    raw_text = ""

                if page_status != PAGE_STATUS_FAILED and len(raw_text) > effective_limits.max_page_chars:
                    page_status = PAGE_STATUS_FAILED
                    page_error = (
                        f"Extracted page character count {len(raw_text)} exceeds "
                        f"max_page_chars={effective_limits.max_page_chars}."
                    )
                    raw_text = ""

                char_count = len(raw_text)
                non_ws_count = sum(1 for ch in raw_text if not ch.isspace())
                word_count = len(raw_text.split())
                is_empty = non_ws_count == 0
                text_sha256 = (
                    None
                    if page_status == PAGE_STATUS_FAILED
                    else hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
                )

                if page_status != PAGE_STATUS_FAILED and is_empty:
                    page_status = PAGE_STATUS_EMPTY_OR_WHITESPACE

                if page_status == PAGE_STATUS_FAILED:
                    summary_base["failed_page_count"] += 1
                    summary_base["failed_page_numbers"].append(page_number)
                    summary_base["errors"].append(
                        f"Physical page {page_number} extraction failed: {page_error}"
                    )
                elif page_status == PAGE_STATUS_EMPTY_OR_WHITESPACE:
                    summary_base["empty_or_whitespace_page_count"] += 1
                    summary_base["empty_page_numbers"].append(page_number)
                else:
                    summary_base["extracted_page_count"] += 1

                summary_base["total_characters"] += char_count
                summary_base["total_non_whitespace_characters"] += non_ws_count
                summary_base["total_words"] += word_count

                page_records.append(
                    {
                        "extraction_schema_version": EXTRACTION_SCHEMA_VERSION,
                        "page_id": page_id,
                        "document_id": doc_id,
                        "source_filename": filename,
                        "source_relative_path": rel_path,
                        "source_sha256": expected_sha256,
                        "page_number": page_number,
                        "page_number_basis": "1_based_physical_pdf_page_index",
                        "total_document_pages": page_count,
                        "extraction_library": "pypdf",
                        "extraction_library_version": pypdf.__version__,
                        "extraction_mode": extraction_mode,
                        "page_status": page_status,
                        "character_count": char_count,
                        "non_whitespace_character_count": non_ws_count,
                        "word_count": word_count,
                        "is_empty_or_whitespace": is_empty,
                        "text_sha256": text_sha256,
                        "extraction_error": page_error,
                        "text": raw_text,
                    }
                )
    except (
        PyPdfError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RecursionError,
        RuntimeError,
        MemoryError,
    ) as exc:
        summary_base["extraction_status"] = DOC_STATUS_PARSING_FAILED
        summary_base["errors"].append(f"PDF parsing error ({type(exc).__name__}): {exc}")
        return summary_base, []
    finally:
        reader = None
        gc.collect()

    summary_base["recorded_page_records"] = len(page_records)

    if summary_base["failed_page_count"] > 0:
        summary_base["extraction_status"] = DOC_STATUS_PARTIAL_PAGE_FAILURES
    elif summary_base["empty_or_whitespace_page_count"] > 0:
        summary_base["extraction_status"] = DOC_STATUS_EXTRACTED_WITH_EMPTY_PAGES
        summary_base["warnings"].append(
            f"{summary_base['empty_or_whitespace_page_count']} physical page(s) returned empty or whitespace-only text "
            "(could be blank separators, pure vector/diagram pages, or scanned images; unverified without inspection)."
        )
    else:
        summary_base["extraction_status"] = DOC_STATUS_EXTRACTED

    return summary_base, page_records


def _publish_jsonl_atomically(
    page_stream_tmp: Path,
    resolved_pages_path: Path,
) -> None:
    """Publish staged JSONL temp file to `resolved_pages_path` using atomic replace."""
    os.replace(page_stream_tmp, resolved_pages_path)


def extract_corpus(
    *,
    manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    baseline_path: Path | None = DEFAULT_BASELINE_PATH,
    pages_jsonl_path: Path = DEFAULT_PAGES_JSONL_PATH,
    extraction_manifest_path: Path = DEFAULT_EXTRACTION_MANIFEST_PATH,
    approved_output_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
    limits: ExtractionLimits | None = None,
    extraction_mode: str = DEFAULT_EXTRACTION_MODE,
    require_corpus_ready: bool = True,
) -> dict[str, Any]:
    """Run sequential page-level extraction over all documents in an M01 manifest.

    Streams page records sequentially to a temporary UTF-8 JSONL file, validates IDs and
    counts, publishes ``extracted_pages.jsonl`` and ``extraction_manifest.json`` safely,
    and automatically runs ``verify_extraction_artifacts`` to verify consistency.
    """
    if extraction_mode != DEFAULT_EXTRACTION_MODE:
        raise ValueError(
            f"Unsupported extraction_mode={extraction_mode!r}; expected {DEFAULT_EXTRACTION_MODE!r}."
        )

    effective_limits = ExtractionLimits() if limits is None else limits
    workspace_resolved = _resolve_workspace_root(workspace_root)
    raw_resolved = _resolve_inside_workspace(
        raw_dir,
        workspace_resolved,
        label="Raw corpus directory",
    )

    manifest_data, manifest_sha256, resolved_manifest = load_and_validate_document_manifest(
        manifest_path,
        workspace_root=workspace_resolved,
    )

    readiness = verify_corpus_readiness_for_extraction(
        manifest_data,
        baseline_path=baseline_path,
        workspace_root=workspace_resolved,
    )
    if require_corpus_ready and not readiness["ready"]:
        raise ExtractionError(
            "Corpus failed pre-extraction readiness checks: " + "; ".join(readiness["errors"])
        )

    resolved_pages_path, resolved_extraction_manifest_path = resolve_safe_extraction_output_paths(
        pages_jsonl_path,
        extraction_manifest_path,
        approved_output_dir=approved_output_dir,
        raw_dir=raw_resolved,
        workspace_root=workspace_resolved,
        overwrite=overwrite,
    )

    pages_preexisted = resolved_pages_path.exists()
    manifest_preexisted = resolved_extraction_manifest_path.exists()

    resolved_pages_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_extraction_manifest_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_docs = sorted(
        manifest_data["documents"],
        key=lambda d: (str(d["document_id"]), str(d["filename"])),
    )

    document_results: list[dict[str, Any]] = []
    corpus_warnings: list[str] = list(readiness["warnings"])
    corpus_errors: list[str] = []
    seen_page_ids: set[str] = set()

    total_pages_seen = 0
    total_page_records_written = 0
    total_extracted_pages = 0
    total_empty_pages = 0
    total_failed_pages = 0
    total_characters = 0
    total_non_whitespace_characters = 0
    total_words = 0

    docs_succeeded = 0
    docs_with_empty_pages = 0
    docs_partial_failures = 0
    docs_failed = 0

    jsonl_tmp_path: Path | None = None
    jsonl_hasher = hashlib.sha256()
    jsonl_size_bytes = 0
    pages_published_fresh = False

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(resolved_pages_path.parent),
            prefix=f".{resolved_pages_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as jsonl_handle:
            jsonl_tmp_path = Path(jsonl_handle.name)

            for doc_record in sorted_docs:
                remaining_budget = max(0, effective_limits.max_total_pages - total_pages_seen)
                doc_summary, page_records = extract_pdf_document(
                    doc_record,
                    raw_resolved,
                    workspace_root=workspace_resolved,
                    limits=effective_limits,
                    remaining_total_pages=remaining_budget,
                    extraction_mode=extraction_mode,
                )
                document_results.append(doc_summary)

                doc_status = doc_summary["extraction_status"]
                if doc_status == DOC_STATUS_EXTRACTED:
                    docs_succeeded += 1
                elif doc_status == DOC_STATUS_EXTRACTED_WITH_EMPTY_PAGES:
                    docs_succeeded += 1
                    docs_with_empty_pages += 1
                elif doc_status == DOC_STATUS_PARTIAL_PAGE_FAILURES:
                    docs_partial_failures += 1
                else:
                    docs_failed += 1

                corpus_warnings.extend(
                    f"[{doc_summary['document_id']}] {msg}"
                    for msg in doc_summary["warnings"]
                )
                corpus_errors.extend(
                    f"[{doc_summary['document_id']}] {msg}"
                    for msg in doc_summary["errors"]
                )

                total_pages_seen += doc_summary["page_count"]
                total_extracted_pages += doc_summary["extracted_page_count"]
                total_empty_pages += doc_summary["empty_or_whitespace_page_count"]
                total_failed_pages += doc_summary["failed_page_count"]
                total_characters += doc_summary["total_characters"]
                total_non_whitespace_characters += doc_summary["total_non_whitespace_characters"]
                total_words += doc_summary["total_words"]

                for page_record in page_records:
                    pid = page_record["page_id"]
                    if pid in seen_page_ids:
                        raise ExtractionError(f"Duplicate page_id detected during extraction: {pid}")
                    seen_page_ids.add(pid)

                    line_bytes = (json.dumps(page_record, ensure_ascii=False) + "\n").encode("utf-8")
                    jsonl_handle.write(line_bytes)
                    jsonl_hasher.update(line_bytes)
                    jsonl_size_bytes += len(line_bytes)
                    total_page_records_written += 1

            jsonl_handle.flush()
            os.fsync(jsonl_handle.fileno())

        pages_output_sha256 = jsonl_hasher.hexdigest()

        if docs_failed == len(sorted_docs):
            run_status = CORPUS_STATUS_FAILED
            ready_for_downstream = False
        elif docs_failed > 0 or docs_partial_failures > 0 or total_failed_pages > 0:
            run_status = CORPUS_STATUS_PARTIALLY_EXTRACTED
            ready_for_downstream = False
        elif total_empty_pages > 0 or corpus_warnings:
            run_status = CORPUS_STATUS_EXTRACTED_WITH_WARNINGS
            ready_for_downstream = True
        else:
            run_status = CORPUS_STATUS_EXTRACTED_OK
            ready_for_downstream = True

        extraction_manifest: dict[str, Any] = {
            "extraction_schema_version": EXTRACTION_SCHEMA_VERSION,
            "generated_at_utc": _utc_now_iso(),
            "extractor_library": "pypdf",
            "extractor_library_version": pypdf.__version__,
            "extraction_mode": extraction_mode,
            "python_version": sys.version.split()[0],
            "text_cleaning_applied": False,
            "page_numbering_note": (
                "page_number is a 1-based physical PDF page index and may differ from printed page labels."
            ),
            "embedded_metadata_policy": (
                "Embedded PDF metadata is preserved separately per document and marked "
                "UNVERIFIED_EMBEDDED_METADATA (authoritative=false)."
            ),
            "corpus_manifest_relative_path": _safe_workspace_relative_posix(
                resolved_manifest, workspace_resolved
            ),
            "corpus_manifest_sha256": manifest_sha256,
            "raw_directory_relative_path": _safe_workspace_relative_posix(
                raw_resolved, workspace_resolved
            ),
            "frozen_baseline_checked": readiness["baseline_checked"],
            "frozen_baseline_status": (
                readiness["baseline_report"].get("baseline_status")
                if readiness["baseline_report"] is not None
                else None
            ),
            "extraction_limits": effective_limits.to_dict(),
            "extraction_run_status": run_status,
            "ready_for_downstream_m02c": ready_for_downstream,
            "summary": {
                "document_count": len(sorted_docs),
                "documents_extracted_clean_or_empty": docs_succeeded,
                "documents_with_empty_pages": docs_with_empty_pages,
                "documents_with_partial_page_failures": docs_partial_failures,
                "documents_failed": docs_failed,
                "total_physical_pages": total_pages_seen,
                "total_page_records_written": total_page_records_written,
                "extracted_nonempty_page_count": total_extracted_pages,
                "empty_or_whitespace_page_count": total_empty_pages,
                "failed_page_count": total_failed_pages,
                "total_characters": total_characters,
                "total_non_whitespace_characters": total_non_whitespace_characters,
                "total_words": total_words,
                "unique_page_id_count": len(seen_page_ids),
                "warning_count": len(corpus_warnings),
                "error_count": len(corpus_errors),
            },
            "outputs": {
                "pages_jsonl": {
                    "relative_path": _safe_workspace_relative_posix(
                        resolved_pages_path, workspace_resolved
                    ),
                    "size_bytes": jsonl_size_bytes,
                    "sha256": pages_output_sha256,
                    "record_count": total_page_records_written,
                    "encoding": "utf-8",
                },
                "extraction_manifest": {
                    "relative_path": _safe_workspace_relative_posix(
                        resolved_extraction_manifest_path, workspace_resolved
                    ),
                    "encoding": "utf-8",
                },
            },
            "warnings": corpus_warnings,
            "errors": corpus_errors,
            "documents": document_results,
        }

        try:
            _publish_jsonl_atomically(jsonl_tmp_path, resolved_pages_path)
            jsonl_tmp_path = None
            if not pages_preexisted:
                pages_published_fresh = True
            _atomic_write_json(extraction_manifest, resolved_extraction_manifest_path)
        except OSError as exc:
            if pages_published_fresh and resolved_pages_path.exists():
                resolved_pages_path.unlink(missing_ok=True)
            raise ExtractionWriteError(
                f"Failed to publish extraction artifacts safely ({type(exc).__name__}): {exc}"
            ) from exc
        except Exception:
            if pages_published_fresh and resolved_pages_path.exists():
                resolved_pages_path.unlink(missing_ok=True)
            raise
    finally:
        if jsonl_tmp_path is not None and jsonl_tmp_path.exists():
            jsonl_tmp_path.unlink(missing_ok=True)
        # Ensure we never leak partial newly-created manifest if failure occurred unexpectedly.
        if (
            not manifest_preexisted
            and pages_published_fresh
            and not resolved_extraction_manifest_path.exists()
            and resolved_pages_path.exists()
        ):
            resolved_pages_path.unlink(missing_ok=True)

    verification = verify_extraction_artifacts(
        resolved_pages_path,
        resolved_extraction_manifest_path,
        document_manifest_path=resolved_manifest,
        workspace_root=workspace_resolved,
    )
    if not verification["verified"]:
        raise ExtractionError(
            "Post-write verification of extraction artifacts failed: "
            + "; ".join(verification["errors"])
        )

    return {
        "extraction_manifest": extraction_manifest,
        "artifact_verification": verification,
        "pages_jsonl_path": resolved_pages_path,
        "extraction_manifest_path": resolved_extraction_manifest_path,
    }


def verify_extraction_artifacts(
    pages_jsonl_path: Path,
    extraction_manifest_path: Path,
    *,
    document_manifest_path: Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Verify consistency, integrity, and completeness between JSONL pages and manifest."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        workspace_resolved = _resolve_workspace_root(workspace_root)
        resolved_pages = _resolve_inside_workspace(
            pages_jsonl_path, workspace_resolved, label="Extracted pages JSONL"
        )
        resolved_ext_manifest = _resolve_inside_workspace(
            extraction_manifest_path, workspace_resolved, label="Extraction manifest"
        )
    except PathSecurityError as exc:
        return {
            "verification_status": ARTIFACT_STATUS_NOT_READY,
            "verified": False,
            "pages_jsonl_sha256": None,
            "pages_jsonl_record_count": 0,
            "unique_page_ids": 0,
            "errors": [str(exc)],
            "warnings": [],
        }

    if _is_link_or_reparse_point(resolved_ext_manifest) or not resolved_ext_manifest.is_file():
        errors.append(
            f"Extraction manifest missing or not a regular file: {resolved_ext_manifest.name}"
        )
    if _is_link_or_reparse_point(resolved_pages) or not resolved_pages.is_file():
        errors.append(
            f"Extracted pages JSONL missing or not a regular file: {resolved_pages.name}"
        )

    if errors:
        return {
            "verification_status": ARTIFACT_STATUS_NOT_READY,
            "verified": False,
            "pages_jsonl_sha256": None,
            "pages_jsonl_record_count": 0,
            "unique_page_ids": 0,
            "errors": errors,
            "warnings": warnings,
        }

    try:
        manifest = json.loads(resolved_ext_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {
            "verification_status": ARTIFACT_STATUS_NOT_READY,
            "verified": False,
            "pages_jsonl_sha256": None,
            "pages_jsonl_record_count": 0,
            "unique_page_ids": 0,
            "errors": [f"Unable to load extraction manifest JSON ({type(exc).__name__})."],
            "warnings": warnings,
        }

    if not isinstance(manifest, dict) or manifest.get("extraction_schema_version") != EXTRACTION_SCHEMA_VERSION:
        errors.append("Extraction manifest schema_version is missing or unsupported.")

    outputs_meta = manifest.get("outputs", {}).get("pages_jsonl", {})
    expected_sha = outputs_meta.get("sha256")
    expected_size = outputs_meta.get("size_bytes")
    expected_records = outputs_meta.get("record_count")

    if document_manifest_path is not None:
        try:
            resolved_doc_manifest = _resolve_inside_workspace(
                document_manifest_path, workspace_resolved, label="Document manifest"
            )
            if not resolved_doc_manifest.is_file():
                errors.append("Referenced document_manifest.json file does not exist.")
            else:
                current_doc_manifest_sha = calculate_sha256(
                    resolved_doc_manifest, chunk_size=DEFAULT_CHUNK_SIZE
                )
                if current_doc_manifest_sha != manifest.get("corpus_manifest_sha256"):
                    errors.append(
                        "Extraction manifest corpus_manifest_sha256 is stale and does not match current document_manifest.json."
                    )
        except (PathSecurityError, OSError) as exc:
            errors.append(f"Unable to verify document_manifest.json freshness ({type(exc).__name__}).")

    doc_entries = manifest.get("documents")
    doc_by_id: dict[str, dict[str, Any]] = {}
    if not isinstance(doc_entries, list):
        errors.append("Extraction manifest 'documents' field must be a list.")
    else:
        for entry in doc_entries:
            if isinstance(entry, dict) and isinstance(entry.get("document_id"), str):
                doc_by_id[entry["document_id"]] = entry

    try:
        actual_size = resolved_pages.stat().st_size
        actual_sha = calculate_sha256(resolved_pages, chunk_size=DEFAULT_CHUNK_SIZE)
    except OSError as exc:
        errors.append(f"Unable to stat or hash extracted JSONL ({type(exc).__name__}): {exc}")
        return {
            "verification_status": ARTIFACT_STATUS_NOT_READY,
            "verified": False,
            "pages_jsonl_sha256": None,
            "pages_jsonl_record_count": 0,
            "unique_page_ids": 0,
            "errors": errors,
            "warnings": warnings,
        }

    if actual_size != expected_size:
        errors.append(
            f"Extracted JSONL byte size mismatch: manifest={expected_size}, actual={actual_size}."
        )
    if actual_sha != expected_sha:
        errors.append(
            f"Extracted JSONL SHA-256 mismatch: manifest={expected_sha}, actual={actual_sha}."
        )

    record_count = 0
    seen_page_ids: set[str] = set()
    pages_seen_per_doc: dict[str, list[int]] = {}

    try:
        with resolved_pages.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.rstrip("\r\n")
                if not stripped:
                    errors.append(f"Unexpected blank line in JSONL at line {line_num}.")
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    errors.append(f"Corrupt JSON line {line_num}: {exc}")
                    continue

                record_count += 1
                if not isinstance(record, dict):
                    errors.append(f"JSONL line {line_num} is not a JSON object.")
                    continue

                pid = record.get("page_id")
                did = record.get("document_id")
                pnum = record.get("page_number")
                pstatus = record.get("page_status")
                text = record.get("text")

                if not isinstance(pid, str) or not pid:
                    errors.append(f"JSONL line {line_num} missing valid page_id.")
                elif pid in seen_page_ids:
                    errors.append(f"Duplicate page_id '{pid}' found in JSONL.")
                else:
                    seen_page_ids.add(pid)

                if not isinstance(did, str) or did not in doc_by_id:
                    errors.append(f"JSONL line {line_num} references unknown document_id '{did}'.")
                else:
                    expected_doc = doc_by_id[did]
                    if record.get("source_sha256") != expected_doc.get("source_sha256"):
                        errors.append(
                            f"JSONL line {line_num} source_sha256 mismatch for document '{did}'."
                        )

                if not _is_non_bool_int(pnum) or pnum < 1:
                    errors.append(f"JSONL line {line_num} has invalid 1-based page_number '{pnum}'.")
                elif isinstance(did, str):
                    pages_seen_per_doc.setdefault(did, []).append(pnum)
                    if isinstance(pid, str) and pid != generate_page_id(did, pnum):
                        errors.append(
                            f"JSONL line {line_num} page_id '{pid}' does not match deterministic format."
                        )

                if pstatus not in VALID_PAGE_STATUSES:
                    errors.append(f"JSONL line {line_num} has invalid page_status '{pstatus}'.")

                if not isinstance(text, str):
                    errors.append(f"JSONL line {line_num} field 'text' must be a string.")
                else:
                    if record.get("character_count") != len(text):
                        errors.append(
                            f"JSONL line {line_num} character_count does not match len(text)."
                        )
                    if record.get("word_count") != len(text.split()):
                        errors.append(
                            f"JSONL line {line_num} word_count does not match whitespace split length."
                        )
                    if pstatus != PAGE_STATUS_FAILED:
                        expected_text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                        if record.get("text_sha256") != expected_text_sha:
                            errors.append(
                                f"JSONL line {line_num} text_sha256 does not match text bytes."
                            )
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"Unable to read extracted JSONL ({type(exc).__name__}): {exc}")

    if record_count != expected_records:
        errors.append(
            f"Extracted JSONL record count mismatch: manifest={expected_records}, actual={record_count}."
        )

    for did, doc_entry in doc_by_id.items():
        expected_doc_records = doc_entry.get("recorded_page_records", 0)
        actual_doc_pages = pages_seen_per_doc.get(did, [])
        if len(actual_doc_pages) != expected_doc_records:
            errors.append(
                f"Document '{did}' record count mismatch: manifest={expected_doc_records}, jsonl={len(actual_doc_pages)}."
            )
        if expected_doc_records > 0:
            expected_seq = list(range(1, doc_entry.get("page_count", 0) + 1))
            if actual_doc_pages != expected_seq:
                errors.append(
                    f"Document '{did}' physical page numbers in JSONL are not contiguous 1..{doc_entry.get('page_count')}."
                )

    verified = len(errors) == 0
    return {
        "verification_status": ARTIFACT_STATUS_VERIFIED if verified else ARTIFACT_STATUS_NOT_READY,
        "verified": verified,
        "pages_jsonl_sha256": actual_sha,
        "pages_jsonl_size_bytes": actual_size,
        "pages_jsonl_record_count": record_count,
        "unique_page_ids": len(seen_page_ids),
        "errors": errors,
        "warnings": warnings,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for M02-B page-level PDF extraction."""
    parser = argparse.ArgumentParser(
        prog="python -m app.ingestion.pdf_extractor",
        description="Run sequential page-level PDF text extraction on verified M01 documents.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_DOCUMENT_MANIFEST_PATH,
        help="Path to M01 document_manifest.json.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Path to read-only raw PDF directory.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help="Path to frozen corpus baseline JSON.",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip frozen baseline check (useful for non-frozen custom manifests).",
    )
    parser.add_argument(
        "--pages-output",
        type=Path,
        default=DEFAULT_PAGES_JSONL_PATH,
        help="Destination path for extracted_pages.jsonl inside approved output dir.",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=DEFAULT_EXTRACTION_MANIFEST_PATH,
        help="Destination path for extraction_manifest.json inside approved output dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Approved workspace-local output directory override (default: data/processed/extracted).",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=None,
        help="Project workspace root override (default: current working directory).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite previously recognized extraction outputs safely.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing extracted_pages.jsonl and extraction_manifest.json without re-extracting.",
    )
    parser.add_argument(
        "--max-file-size-bytes",
        type=int,
        default=ExtractionLimits.max_file_size_bytes,
        help="Maximum single-PDF byte size limit.",
    )
    parser.add_argument(
        "--max-pages-per-doc",
        type=int,
        default=ExtractionLimits.max_pages_per_document,
        help="Maximum pages per PDF document.",
    )
    parser.add_argument(
        "--max-total-pages",
        type=int,
        default=ExtractionLimits.max_total_pages,
        help="Maximum total pages across a corpus extraction run.",
    )
    parser.add_argument(
        "--max-page-chars",
        type=int,
        default=ExtractionLimits.max_page_chars,
        help="Maximum character length allowed for a single page.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for page-level PDF text extraction and verification."""
    _configure_utf8_streams()
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_only:
        verification = verify_extraction_artifacts(
            args.pages_output,
            args.manifest_output,
            document_manifest_path=args.manifest,
            workspace_root=args.workspace_root,
        )
        print(json.dumps(verification, indent=2, ensure_ascii=False))
        return 0 if verification["verified"] else 1

    try:
        limits = ExtractionLimits(
            max_file_size_bytes=args.max_file_size_bytes,
            max_pages_per_document=args.max_pages_per_doc,
            max_total_pages=args.max_total_pages,
            max_page_chars=args.max_page_chars,
        )
        result = extract_corpus(
            manifest_path=args.manifest,
            raw_dir=args.raw_dir,
            baseline_path=None if args.no_baseline else args.baseline,
            pages_jsonl_path=args.pages_output,
            extraction_manifest_path=args.manifest_output,
            approved_output_dir=args.output_dir,
            workspace_root=args.workspace_root,
            overwrite=args.overwrite,
            limits=limits,
        )
    except (ExtractionError, ExtractionWriteError, PathSecurityError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    manifest = result["extraction_manifest"]
    verification = result["artifact_verification"]
    summary = manifest["summary"]
    print(
        json.dumps(
            {
                "extraction_run_status": manifest["extraction_run_status"],
                "ready_for_downstream_m02c": manifest["ready_for_downstream_m02c"],
                "artifact_verification_status": verification["verification_status"],
                "summary": summary,
                "pages_jsonl": manifest["outputs"]["pages_jsonl"],
                "extraction_manifest": manifest["outputs"]["extraction_manifest"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if manifest["ready_for_downstream_m02c"] and verification["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
