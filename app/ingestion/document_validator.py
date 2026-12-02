"""Lightweight, standard-library PDF validation and provenance manifest builder.

Performs preliminary structural checks (existence, extension, non-empty, PDF
header signature, and PDF %%EOF tail marker), streaming 64 KB SHA-256 hashing,
exact duplicate detection, symlink/junction/reparse-point rejection, explicit
document ID collision detection, atomic manifest writing, and frozen benchmark
corpus baseline verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

MANIFEST_SCHEMA_VERSION = "1.1.0"
BASELINE_SCHEMA_VERSION = "1.0.0"
SUPPORTED_BASELINE_SCHEMA_VERSIONS = {BASELINE_SCHEMA_VERSION}
DEFAULT_CHUNK_SIZE = 65536  # 64 KB streaming block size
DEFAULT_APPROVED_OUTPUT_DIR = Path("data/processed")
DEFAULT_APPROVED_BASELINE_DIR = Path("configs")
DEFAULT_MANIFEST_FILENAME = "document_manifest.json"
DEFAULT_BASELINE_PATH = Path("configs/frozen_corpus_baseline.json")
SHA256_HEX_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
PDF_HEADER_PREFIX = b"%PDF-"
PDF_END_MARKER = b"%%EOF"
PDF_HEADER_SCAN_BYTES = 1024
PDF_TAIL_SCAN_BYTES = 4096

# Provenance hints derived strictly from known corpus identifiers/filenames.
# Titles and inferred URLs here are explicitly marked as filename-inferred and
# NOT content-verified until PDF extraction and inspection in later milestones.
KNOWN_CORPUS_PROVENANCE: dict[str, dict[str, str | None]] = {
    "1706.03762v7.pdf": {
        "title": "Attention Is All You Need",
        "document_type": "research_paper",
        "publication_identifier": "arXiv:1706.03762v7",
        "source_url": "https://arxiv.org/abs/1706.03762v7",
        "source_verification_status": "INFERRED_FROM_FILENAME",
    },
    "1901.04085v5.pdf": {
        "title": "Passage Reranking with BERT",
        "document_type": "research_paper",
        "publication_identifier": "arXiv:1901.04085v5",
        "source_url": "https://arxiv.org/abs/1901.04085v5",
        "source_verification_status": "INFERRED_FROM_FILENAME",
    },
    "2005.11401v4.pdf": {
        "title": "Original RAG Research Paper",
        "document_type": "research_paper",
        "publication_identifier": "arXiv:2005.11401v4",
        "source_url": "https://arxiv.org/abs/2005.11401v4",
        "source_verification_status": "INFERRED_FROM_FILENAME",
    },
    "2020.emnlp-main.550.pdf": {
        "title": "Dense Passage Retrieval",
        "document_type": "research_paper",
        "publication_identifier": "ACL:2020.emnlp-main.550",
        "source_url": "https://aclanthology.org/2020.emnlp-main.550/",
        "source_verification_status": "INFERRED_FROM_FILENAME",
    },
    "2024.eacl-demo.16.pdf": {
        "title": "RAGAS Evaluation",
        "document_type": "research_paper",
        "publication_identifier": "ACL:2024.eacl-demo.16",
        "source_url": "https://aclanthology.org/2024.eacl-demo.16/",
        "source_verification_status": "INFERRED_FROM_FILENAME",
    },
    "2312.10997v5.pdf": {
        "title": "Advanced RAG Survey",
        "document_type": "research_paper",
        "publication_identifier": "arXiv:2312.10997v5",
        "source_url": "https://arxiv.org/abs/2312.10997v5",
        "source_verification_status": "INFERRED_FROM_FILENAME",
    },
    "cs224n-2019-notes01-wordvecs1.pdf": {
        "title": "Stanford NLP Word Vectors",
        "document_type": "lecture_notes",
        "publication_identifier": None,
        "source_url": None,
        "source_verification_status": "NOT_VERIFIED",
    },
    "D19-1410.pdf": {
        "title": "Sentence-BERT",
        "document_type": "research_paper",
        "publication_identifier": "ACL:D19-1410",
        "source_url": "https://aclanthology.org/D19-1410/",
        "source_verification_status": "INFERRED_FROM_FILENAME",
    },
    "Machine Learning Glossary_ ML Fundamentals  _  Google for Developers.pdf": {
        "title": "Google Machine Learning Glossary",
        "document_type": "glossary",
        "publication_identifier": None,
        "source_url": None,
        "source_verification_status": "NOT_VERIFIED",
    },
    "N19-1423.pdf": {
        "title": "BERT",
        "document_type": "research_paper",
        "publication_identifier": "ACL:N19-1423",
        "source_url": "https://aclanthology.org/N19-1423/",
        "source_verification_status": "INFERRED_FROM_FILENAME",
    },
}


class PathSecurityError(ValueError):
    """Raised when a path, symlink, junction, or reparse point violates containment."""


class ManifestWriteError(ValueError):
    """Raised when a manifest output path or existing destination target is unsafe."""


class BaselineWriteError(ValueError):
    """Raised when a frozen baseline output path or existing target is unsafe."""


def _normalize_for_lookup(filename: str) -> str:
    """Collapse non-breaking/repeated whitespace for resilient filename matching."""
    return re.sub(r"\s+", " ", filename.replace("\u00a0", " ")).strip()


_NORMALIZED_PROVENANCE_INDEX: dict[str, dict[str, str | None]] = {
    _normalize_for_lookup(name): meta for name, meta in KNOWN_CORPUS_PROVENANCE.items()
}


def _is_link_or_reparse_point(path: Path) -> bool:
    """Return True if `path` is a symlink, Windows junction, or reparse point."""
    if path.is_symlink():
        return True
    if hasattr(path, "is_junction") and path.is_junction():
        return True
    try:
        lstat_res = path.lstat()
    except FileNotFoundError:
        return False
    attrs = getattr(lstat_res, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(attrs & reparse_flag)


def _check_no_links_between(base_dir: Path, target_path: Path) -> None:
    """Reject symlinks, junctions, or reparse points on `base_dir` or descendants."""
    if _is_link_or_reparse_point(base_dir):
        raise PathSecurityError(
            f"Approved directory '{base_dir.name}' is a symbolic link, junction, or reparse point."
        )
    if _is_link_or_reparse_point(target_path):
        raise PathSecurityError(
            f"Symbolic link, junction, or reparse point rejected: '{target_path.name}'."
        )

    # Check intermediate existing parent directories under `base_dir` when lexically nested.
    try:
        abs_base = Path(os.path.abspath(base_dir))
        abs_target = Path(os.path.abspath(target_path))
        rel = abs_target.relative_to(abs_base)
    except ValueError:
        return

    current = abs_base
    for part in rel.parts:
        current = current / part
        if current.exists() and _is_link_or_reparse_point(current):
            raise PathSecurityError(
                f"Path component '{part}' is a symbolic link, junction, or reparse point."
            )


def _safe_display_relative_path(
    file_path: Path,
    approved_dir: Path,
    workspace_root: Path | None = None,
) -> str:
    """Produce a sanitized relative path string without leaking machine-specific prefixes."""
    candidate = Path(file_path)
    try:
        abs_candidate = Path(os.path.abspath(candidate))
        effective_base = (
            Path(os.path.abspath(Path.cwd()))
            if workspace_root is None
            else Path(os.path.abspath(workspace_root))
        )
        if abs_candidate.is_relative_to(effective_base):
            return abs_candidate.relative_to(effective_base).as_posix()
        abs_approved = Path(os.path.abspath(approved_dir))
        if abs_candidate.is_relative_to(abs_approved):
            return Path(
                approved_dir.name, abs_candidate.relative_to(abs_approved)
            ).as_posix()
    except OSError:
        pass
    return candidate.name


def resolve_safe_path(
    target_path: Path,
    approved_dir: Path,
    project_root: Path | None = None,
) -> Path:
    """Resolve `target_path` and verify strict containment inside `approved_dir`.

    Rejects `..` directory traversal, symbolic links (including internal links),
    Windows junctions, reparse points, and paths resolving outside `approved_dir`
    or `project_root`.
    """
    approved_path = Path(approved_dir)
    candidate = Path(target_path)

    _check_no_links_between(approved_path, candidate)

    try:
        approved_resolved = approved_path.resolve(strict=False)
        resolved_candidate = candidate.resolve(strict=False)
    except RuntimeError as exc:
        raise PathSecurityError(
            f"Unable to safely resolve path '{candidate.name}' due to path loop."
        ) from exc

    if not resolved_candidate.is_relative_to(approved_resolved):
        raise PathSecurityError(
            f"Path '{candidate.name}' resolves outside approved directory '{approved_path.name}'."
        )
    if resolved_candidate == approved_resolved:
        raise PathSecurityError(
            f"Path '{candidate.name}' resolves to the approved directory itself, not a file inside it."
        )
    if project_root is not None:
        project_resolved = Path(project_root).resolve(strict=False)
        if not approved_resolved.is_relative_to(project_resolved):
            raise PathSecurityError(
                f"Approved directory '{approved_path.name}' is outside project workspace."
            )
        if not resolved_candidate.is_relative_to(project_resolved):
            raise PathSecurityError(
                f"Path '{candidate.name}' resolves outside project workspace."
            )
    return resolved_candidate


def to_relative_posix(file_path: Path, base_dir: Path | None = None) -> str:
    """Convert a path to a portable POSIX relative path without machine prefixes."""
    resolved_file = file_path.resolve(strict=False)
    effective_base = Path.cwd() if base_dir is None else Path(base_dir)
    resolved_base = effective_base.resolve(strict=False)
    if resolved_file.is_relative_to(resolved_base):
        return resolved_file.relative_to(resolved_base).as_posix()
    return Path(file_path.parent.name, file_path.name).as_posix()


def calculate_sha256(file_path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Compute lowercase hexadecimal SHA-256 hash using bounded streaming blocks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_pdf_header(file_path: Path, scan_bytes: int = PDF_HEADER_SCAN_BYTES) -> bool:
    """Check whether a file begins with a preliminary `%PDF-` signature.

    Allows an optional UTF-8 BOM or leading ASCII whitespace before `%PDF-`.
    This is only a preliminary check and does not guarantee full PDF validity.
    """
    with Path(file_path).open("rb") as handle:
        head = handle.read(scan_bytes)
    if not head:
        return False
    stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    return stripped.startswith(PDF_HEADER_PREFIX)


def check_pdf_end_marker(file_path: Path, tail_bytes: int = PDF_TAIL_SCAN_BYTES) -> bool:
    """Check whether `%%EOF` appears within the trailing bytes of a file.

    Seeks from file end to keep memory usage O(1) regardless of file size.
    This is only a preliminary check and does not guarantee full PDF validity.
    """
    path_obj = Path(file_path)
    size = path_obj.stat().st_size
    if size == 0:
        return False
    offset = max(0, size - tail_bytes)
    with path_obj.open("rb") as handle:
        handle.seek(offset)
        tail = handle.read(tail_bytes)
    return PDF_END_MARKER in tail


def generate_document_id(relative_path: str, sha256_hex: str) -> str:
    """Generate a deterministic, citation-friendly document ID.

    Combines a sanitized filename stem with a short SHA-256 digest of
    `(relative_path, sha256_hex)` so repeated runs on unchanged files return
    the exact same ID. Manifest-level collision validation checks uniqueness.
    """
    stem = Path(relative_path).stem
    ascii_slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    if not ascii_slug:
        ascii_slug = "doc"
    ascii_slug = ascii_slug[:32].rstrip("_")
    identity_digest = hashlib.sha256(
        f"{relative_path}:{sha256_hex}".encode("utf-8")
    ).hexdigest()[:8]
    return f"doc_{ascii_slug}_{identity_digest}"


def _infer_provenance(filename: str) -> dict[str, str | None]:
    """Return filename-inferred provenance metadata without fabricating fields."""
    if filename in KNOWN_CORPUS_PROVENANCE:
        info = KNOWN_CORPUS_PROVENANCE[filename]
        return {
            "title": info["title"],
            "title_verification_status": "INFERRED_FROM_FILENAME",
            "document_type": info["document_type"] or "pdf_document",
            "publication_identifier": info["publication_identifier"],
            "source_url": info["source_url"],
            "source_verification_status": info["source_verification_status"] or "NOT_VERIFIED",
        }
    normalized = _normalize_for_lookup(filename)
    if normalized in _NORMALIZED_PROVENANCE_INDEX:
        info = _NORMALIZED_PROVENANCE_INDEX[normalized]
        return {
            "title": info["title"],
            "title_verification_status": "INFERRED_FROM_FILENAME",
            "document_type": info["document_type"] or "pdf_document",
            "publication_identifier": info["publication_identifier"],
            "source_url": info["source_url"],
            "source_verification_status": info["source_verification_status"] or "NOT_VERIFIED",
        }
    inferred_title = _normalize_for_lookup(Path(filename).stem).replace("_", " ")
    return {
        "title": inferred_title or filename,
        "title_verification_status": "INFERRED_FROM_FILENAME",
        "document_type": "pdf_document",
        "publication_identifier": None,
        "source_url": None,
        "source_verification_status": "NOT_VERIFIED",
    }


def _sanitized_os_error_message(exc: OSError, relative_path: str) -> str:
    """Format an OSError without exposing absolute machine filesystem paths."""
    return f"File access error ({type(exc).__name__}): unable to access '{relative_path}'."


def _build_document_record(
    *,
    document_id: str,
    filename: str,
    relative_path: str,
    provenance: dict[str, str | None],
    size_bytes: int,
    sha256: str | None,
    pdf_header_valid: bool,
    pdf_end_marker_found: bool,
    duplicate_status: str,
    duplicate_of: str | None,
    validation_status: str,
    informational_notices: list[str],
    filename_notices: list[str],
    validation_warnings: list[str],
    errors: list[str],
    validated_at: str,
) -> dict[str, Any]:
    """Assemble a manifest document record with clear notice/warning/error separation."""
    combined_warnings = validation_warnings + filename_notices + informational_notices
    return {
        "document_id": document_id,
        "filename": filename,
        "relative_path": relative_path,
        "title": provenance["title"],
        "title_verification_status": provenance["title_verification_status"],
        "document_type": provenance["document_type"],
        "publication_identifier": provenance["publication_identifier"],
        "source_url": provenance["source_url"],
        "source_verification_status": provenance["source_verification_status"],
        "size_bytes": size_bytes,
        "sha256": sha256,
        "pdf_header_valid": pdf_header_valid,
        "pdf_end_marker_found": pdf_end_marker_found,
        "duplicate_status": duplicate_status,
        "duplicate_of": duplicate_of,
        "validation_status": validation_status,
        "informational_notices": informational_notices,
        "filename_notices": filename_notices,
        "validation_warnings": validation_warnings,
        "warnings": combined_warnings,
        "errors": errors,
        "license_status": "NOT_VERIFIED",
        "validated_at": validated_at,
    }


def _scan_raw_directory(
    raw_dir: Path,
    project_root: Path | None = None,
) -> tuple[list[Path], list[dict[str, str]]]:
    """Inspect `raw_dir` deterministically, separating valid PDFs and anomalies."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw document directory does not exist: {raw_path.name}")
    if _is_link_or_reparse_point(raw_path):
        raise PathSecurityError(
            f"Raw document directory '{raw_path.name}' cannot be a symbolic link, junction, or reparse point."
        )
    if not raw_path.is_dir():
        raise NotADirectoryError(f"Expected directory, got file: {raw_path.name}")
    if project_root is not None:
        raw_resolved = raw_path.resolve(strict=False)
        root_resolved = Path(project_root).resolve(strict=False)
        if not raw_resolved.is_relative_to(root_resolved):
            raise PathSecurityError(
                f"Raw document directory '{raw_path.name}' resolves outside project workspace."
            )

    pdf_files: list[Path] = []
    unexpected_entries: list[dict[str, str]] = []

    entries: list[Path]
    try:
        entries = sorted(raw_path.iterdir(), key=lambda p: (p.name.casefold(), p.name))
    except OSError as exc:
        raise PermissionError(
            f"Unable to list raw document directory '{raw_path.name}' ({type(exc).__name__})."
        ) from exc
    for entry in entries:
        try:
            if _is_link_or_reparse_point(entry):
                unexpected_entries.append(
                    {
                        "name": entry.name,
                        "reason": "SYMBOLIC_LINK_OR_REPARSE_POINT",
                        "detail": (
                            f"Rejected symbolic link, junction, or reparse point '{entry.name}'."
                        ),
                    }
                )
                continue
            resolved = resolve_safe_path(entry, raw_path, project_root=project_root)
        except PathSecurityError as exc:
            reason = (
                "SYMBOLIC_LINK_OR_REPARSE_POINT"
                if "symbolic link" in str(exc).lower() or "reparse" in str(exc).lower()
                else "PATH_OUTSIDE_APPROVED_DIR"
            )
            unexpected_entries.append(
                {
                    "name": entry.name,
                    "reason": reason,
                    "detail": str(exc),
                }
            )
            continue
        except OSError as exc:
            # Preserve .pdf entries so per-file validation records FAILED_PRELIMINARY.
            if entry.suffix.lower() == ".pdf":
                pdf_files.append(entry)
            else:
                unexpected_entries.append(
                    {
                        "name": entry.name,
                        "reason": "ENTRY_ACCESS_ERROR",
                        "detail": f"Unable to inspect entry ({type(exc).__name__}).",
                    }
                )
            continue

        try:
            is_dir = resolved.is_dir()
        except OSError:
            is_dir = False

        if is_dir:
            unexpected_entries.append(
                {
                    "name": entry.name,
                    "reason": "UNEXPECTED_DIRECTORY",
                    "detail": "Subdirectories are not expected in the raw PDF directory.",
                }
            )
            continue

        if entry.suffix.lower() != ".pdf":
            unexpected_entries.append(
                {
                    "name": entry.name,
                    "reason": "UNEXPECTED_NON_PDF_FILE",
                    "detail": f"Unsupported file extension '{entry.suffix or '<none>'}'.",
                }
            )
            continue

        pdf_files.append(entry)

    return pdf_files, unexpected_entries


def discover_pdf_files(
    raw_dir: Path,
    project_root: Path | None = None,
) -> list[Path]:
    """Discover `.pdf` files inside `raw_dir` safely and deterministically.

    Excludes symlinks (including internal links), junctions, reparse points,
    escaping paths, subdirectories, and non-PDF files.
    """
    pdf_files, _ = _scan_raw_directory(raw_dir, project_root=project_root)
    return pdf_files


def validate_single_document(
    file_path: Path,
    approved_dir: Path,
    workspace_root: Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Validate one PDF file inside `approved_dir` and return its metadata record."""
    validated_at = datetime.now(timezone.utc).isoformat()
    candidate = Path(file_path)
    filename = candidate.name
    provenance = _infer_provenance(filename)
    informational_notices: list[str] = []
    filename_notices: list[str] = []
    validation_warnings: list[str] = []
    errors: list[str] = []

    fallback_rel = _safe_display_relative_path(candidate, approved_dir, workspace_root)
    effective_project_root = project_root if project_root is not None else workspace_root

    try:
        resolved_path = resolve_safe_path(
            candidate, approved_dir, project_root=effective_project_root
        )
    except PathSecurityError as exc:
        errors.append(str(exc))
        return _build_document_record(
            document_id=generate_document_id(fallback_rel, "path_security_error"),
            filename=filename,
            relative_path=fallback_rel,
            provenance=provenance,
            size_bytes=0,
            sha256=None,
            pdf_header_valid=False,
            pdf_end_marker_found=False,
            duplicate_status="NOT_CHECKED",
            duplicate_of=None,
            validation_status="FAILED_PRELIMINARY",
            informational_notices=informational_notices,
            filename_notices=filename_notices,
            validation_warnings=validation_warnings,
            errors=errors,
            validated_at=validated_at,
        )
    except OSError as exc:
        errors.append(_sanitized_os_error_message(exc, fallback_rel))
        return _build_document_record(
            document_id=generate_document_id(fallback_rel, "os_error"),
            filename=filename,
            relative_path=fallback_rel,
            provenance=provenance,
            size_bytes=0,
            sha256=None,
            pdf_header_valid=False,
            pdf_end_marker_found=False,
            duplicate_status="NOT_CHECKED",
            duplicate_of=None,
            validation_status="FAILED_PRELIMINARY",
            informational_notices=informational_notices,
            filename_notices=filename_notices,
            validation_warnings=validation_warnings,
            errors=errors,
            validated_at=validated_at,
        )

    relative_path = to_relative_posix(resolved_path, workspace_root)
    size_bytes = 0
    sha256_hex: str | None = None

    try:
        if not resolved_path.exists():
            errors.append(f"File does not exist: {relative_path}")
            return _build_document_record(
                document_id=generate_document_id(relative_path, "missing_file"),
                filename=filename,
                relative_path=relative_path,
                provenance=provenance,
                size_bytes=0,
                sha256=None,
                pdf_header_valid=False,
                pdf_end_marker_found=False,
                duplicate_status="NOT_CHECKED",
                duplicate_of=None,
                validation_status="FAILED_PRELIMINARY",
                informational_notices=informational_notices,
                filename_notices=filename_notices,
                validation_warnings=validation_warnings,
                errors=errors,
                validated_at=validated_at,
            )

        if not resolved_path.is_file():
            errors.append(f"Target path is not a regular file: {relative_path}")
            return _build_document_record(
                document_id=generate_document_id(relative_path, "not_a_file"),
                filename=filename,
                relative_path=relative_path,
                provenance=provenance,
                size_bytes=0,
                sha256=None,
                pdf_header_valid=False,
                pdf_end_marker_found=False,
                duplicate_status="NOT_CHECKED",
                duplicate_of=None,
                validation_status="FAILED_PRELIMINARY",
                informational_notices=informational_notices,
                filename_notices=filename_notices,
                validation_warnings=validation_warnings,
                errors=errors,
                validated_at=validated_at,
            )

        size_bytes = resolved_path.stat().st_size
        sha256_hex = calculate_sha256(resolved_path, chunk_size=chunk_size)
        document_id = generate_document_id(relative_path, sha256_hex)

        if resolved_path.suffix.lower() != ".pdf":
            errors.append(
                f"Unsupported file extension '{resolved_path.suffix or '<none>'}'; expected '.pdf'."
            )
            return _build_document_record(
                document_id=document_id,
                filename=filename,
                relative_path=relative_path,
                provenance=provenance,
                size_bytes=size_bytes,
                sha256=sha256_hex,
                pdf_header_valid=False,
                pdf_end_marker_found=False,
                duplicate_status="NOT_CHECKED",
                duplicate_of=None,
                validation_status="FAILED_PRELIMINARY",
                informational_notices=informational_notices,
                filename_notices=filename_notices,
                validation_warnings=validation_warnings,
                errors=errors,
                validated_at=validated_at,
            )

        if size_bytes == 0:
            errors.append("File is empty (0 bytes).")
            return _build_document_record(
                document_id=document_id,
                filename=filename,
                relative_path=relative_path,
                provenance=provenance,
                size_bytes=0,
                sha256=sha256_hex,
                pdf_header_valid=False,
                pdf_end_marker_found=False,
                duplicate_status="NOT_CHECKED",
                duplicate_of=None,
                validation_status="FAILED_PRELIMINARY",
                informational_notices=informational_notices,
                filename_notices=filename_notices,
                validation_warnings=validation_warnings,
                errors=errors,
                validated_at=validated_at,
            )

        header_valid = check_pdf_header(resolved_path)
        end_marker_found = check_pdf_end_marker(resolved_path)

    except OSError as exc:
        errors.append(_sanitized_os_error_message(exc, relative_path))
        fallback_hash_seed = sha256_hex if sha256_hex is not None else "io_error"
        return _build_document_record(
            document_id=generate_document_id(relative_path, fallback_hash_seed),
            filename=filename,
            relative_path=relative_path,
            provenance=provenance,
            size_bytes=size_bytes,
            sha256=sha256_hex,
            pdf_header_valid=False,
            pdf_end_marker_found=False,
            duplicate_status="NOT_CHECKED",
            duplicate_of=None,
            validation_status="FAILED_PRELIMINARY",
            informational_notices=informational_notices,
            filename_notices=filename_notices,
            validation_warnings=validation_warnings,
            errors=errors,
            validated_at=validated_at,
        )

    if not header_valid:
        errors.append("Missing preliminary '%PDF-' header signature.")
    if not end_marker_found:
        validation_warnings.append(
            "Missing preliminary '%%EOF' end marker in trailing bytes; file may be truncated or non-standard."
        )
    if "\u00a0" in filename:
        filename_notices.append(
            "Filename contains non-breaking space characters (U+00A0); preserve exact filename and quote shell paths."
        )
    informational_notices.append(
        "Preliminary structural checks only; full PDF parsing and text extraction quality are not yet verified."
    )

    if errors:
        status = "FAILED_PRELIMINARY"
    elif validation_warnings:
        status = "WARNING_PRELIMINARY"
    else:
        status = "PASSED_PRELIMINARY"

    return _build_document_record(
        document_id=document_id,
        filename=filename,
        relative_path=relative_path,
        provenance=provenance,
        size_bytes=size_bytes,
        sha256=sha256_hex,
        pdf_header_valid=header_valid,
        pdf_end_marker_found=end_marker_found,
        duplicate_status="UNIQUE",
        duplicate_of=None,
        validation_status=status,
        informational_notices=informational_notices,
        filename_notices=filename_notices,
        validation_warnings=validation_warnings,
        errors=errors,
        validated_at=validated_at,
    )


def validate_corpus(
    raw_dir: Path,
    workspace_root: Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    project_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Sequentially validate all PDFs in `raw_dir`, detecting duplicates and ID collisions."""
    raw_path = Path(raw_dir)
    effective_project_root = project_root if project_root is not None else workspace_root
    pdf_files, unexpected_entries = _scan_raw_directory(
        raw_path, project_root=effective_project_root
    )

    records: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    seen_ids: dict[str, str] = {}

    for pdf_path in pdf_files:
        record = validate_single_document(
            file_path=pdf_path,
            approved_dir=raw_path,
            workspace_root=workspace_root,
            chunk_size=chunk_size,
            project_root=effective_project_root,
        )

        # Explicit uniqueness check across all manifest document IDs.
        doc_id = record["document_id"]
        if doc_id in seen_ids:
            first_rel_path = seen_ids[doc_id]
            collision_msg = (
                f"Document ID collision detected for '{doc_id}' "
                f"(collides with '{first_rel_path}')."
            )
            record["errors"].append(collision_msg)
            record["validation_status"] = "FAILED_PRELIMINARY"
        else:
            seen_ids[doc_id] = record["relative_path"]

        file_hash = record.get("sha256")
        if file_hash and record["size_bytes"] > 0 and record["validation_status"] != "FAILED_PRELIMINARY":
            if file_hash in seen_hashes:
                original_id = seen_hashes[file_hash]
                dup_msg = (
                    f"Exact byte-identical duplicate of document '{original_id}' "
                    f"(SHA-256: {file_hash})."
                )
                record["duplicate_status"] = "EXACT_DUPLICATE"
                record["duplicate_of"] = original_id
                record["validation_warnings"].append(dup_msg)
                record["warnings"] = (
                    record["validation_warnings"]
                    + record["filename_notices"]
                    + record["informational_notices"]
                )
                if record["validation_status"] == "PASSED_PRELIMINARY":
                    record["validation_status"] = "WARNING_PRELIMINARY"
            else:
                seen_hashes[file_hash] = doc_id
                record["duplicate_status"] = "UNIQUE"
                record["duplicate_of"] = None

        records.append(record)

    return records, unexpected_entries


def _is_non_bool_int(value: Any) -> bool:
    """Return True only for real ints (excluding bool, which subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_portable_relative_path(value: Any) -> bool:
    """Validate that `value` is a non-empty, portable, traversal-free relative POSIX path."""
    if not isinstance(value, str) or not value.strip():
        return False
    if "\\" in value or ":" in value or value.startswith("/"):
        return False
    posix_path = PurePosixPath(value)
    win_path = PureWindowsPath(value)
    if posix_path.is_absolute() or win_path.is_absolute():
        return False
    if any(part in ("", ".", "..") for part in posix_path.parts):
        return False
    return True


def validate_frozen_baseline_schema(baseline: Any) -> list[str]:
    """Validate frozen corpus baseline structure, types, uniqueness, and count sums.

    Returns a list of descriptive validation error strings (empty if valid).
    Never raises KeyError or TypeError on malformed input.
    """
    errors: list[str] = []
    if not isinstance(baseline, dict):
        return ["Frozen corpus baseline must be a JSON object."]

    required_top_keys = (
        "baseline_schema_version",
        "baseline_name",
        "frozen_at",
        "corpus_directory",
        "expected_document_count",
        "expected_total_size_bytes",
        "documents",
    )
    for key in required_top_keys:
        if key not in baseline:
            errors.append(f"Missing required top-level baseline field '{key}'.")

    version = baseline.get("baseline_schema_version")
    if "baseline_schema_version" in baseline:
        if not isinstance(version, str) or not version.strip():
            errors.append("Field 'baseline_schema_version' must be a non-empty string.")
        elif version not in SUPPORTED_BASELINE_SCHEMA_VERSIONS:
            errors.append(
                f"Unsupported baseline_schema_version '{version}'; "
                f"supported: {sorted(SUPPORTED_BASELINE_SCHEMA_VERSIONS)}."
            )

    for str_field in ("baseline_name", "frozen_at"):
        if str_field in baseline:
            val = baseline.get(str_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Field '{str_field}' must be a non-empty string.")

    if "corpus_directory" in baseline:
        corpus_dir = baseline.get("corpus_directory")
        if not _is_portable_relative_path(corpus_dir):
            errors.append(
                "Field 'corpus_directory' must be a non-empty portable relative POSIX path."
            )

    exp_count = baseline.get("expected_document_count")
    if "expected_document_count" in baseline:
        if not _is_non_bool_int(exp_count) or exp_count <= 0:
            errors.append("Field 'expected_document_count' must be a positive integer.")

    exp_total_size = baseline.get("expected_total_size_bytes")
    if "expected_total_size_bytes" in baseline:
        if not _is_non_bool_int(exp_total_size) or exp_total_size <= 0:
            errors.append(
                "Field 'expected_total_size_bytes' must be a positive integer."
            )

    docs = baseline.get("documents")
    if "documents" in baseline:
        if not isinstance(docs, list):
            errors.append("Field 'documents' must be a non-empty list.")
            return errors
        if len(docs) == 0:
            errors.append("Field 'documents' must not be empty.")
            return errors
    else:
        return errors

    required_doc_keys = (
        "document_id",
        "filename",
        "relative_path",
        "size_bytes",
        "sha256",
    )
    seen_ids: set[str] = set()
    seen_filenames: set[str] = set()
    seen_rel_paths: set[str] = set()
    seen_hashes: set[str] = set()
    computed_size_sum = 0
    all_sizes_valid = True

    for idx, doc in enumerate(docs):
        if not isinstance(doc, dict):
            errors.append(f"Baseline document at index {idx} must be a JSON object.")
            all_sizes_valid = False
            continue

        for key in required_doc_keys:
            if key not in doc:
                errors.append(
                    f"Baseline document at index {idx} is missing required field '{key}'."
                )

        doc_id = doc.get("document_id")
        if "document_id" in doc:
            if not isinstance(doc_id, str) or not doc_id.strip():
                errors.append(
                    f"Baseline document at index {idx}: 'document_id' must be a non-empty string."
                )
            elif doc_id in seen_ids:
                errors.append(
                    f"Duplicate 'document_id' in frozen baseline: '{doc_id}'."
                )
            else:
                seen_ids.add(doc_id)

        filename = doc.get("filename")
        filename_valid = False
        if "filename" in doc:
            if (
                not isinstance(filename, str)
                or not filename.strip()
                or "/" in filename
                or "\\" in filename
                or filename in (".", "..")
            ):
                errors.append(
                    f"Baseline document at index {idx}: 'filename' must be a non-empty bare filename."
                )
            elif filename in seen_filenames:
                errors.append(
                    f"Duplicate 'filename' in frozen baseline: '{filename}'."
                )
            else:
                seen_filenames.add(filename)
                filename_valid = True

        rel_path = doc.get("relative_path")
        if "relative_path" in doc:
            if not _is_portable_relative_path(rel_path):
                errors.append(
                    f"Baseline document at index {idx}: 'relative_path' must be a portable relative POSIX path."
                )
            else:
                if filename_valid and PurePosixPath(rel_path).name != filename:
                    errors.append(
                        f"Baseline document at index {idx}: 'relative_path' filename does not match 'filename'."
                    )
                if rel_path in seen_rel_paths:
                    errors.append(
                        f"Duplicate 'relative_path' in frozen baseline: '{rel_path}'."
                    )
                else:
                    seen_rel_paths.add(rel_path)

        size_bytes = doc.get("size_bytes")
        if "size_bytes" in doc:
            if not _is_non_bool_int(size_bytes) or size_bytes <= 0:
                errors.append(
                    f"Baseline document at index {idx}: 'size_bytes' must be a positive integer."
                )
                all_sizes_valid = False
            else:
                computed_size_sum += size_bytes
        else:
            all_sizes_valid = False

        sha256_val = doc.get("sha256")
        if "sha256" in doc:
            if not isinstance(sha256_val, str) or not SHA256_HEX_PATTERN.fullmatch(
                sha256_val
            ):
                errors.append(
                    f"Baseline document at index {idx}: 'sha256' must be exactly 64 hexadecimal characters."
                )
            else:
                norm_hash = sha256_val.lower()
                if norm_hash in seen_hashes:
                    errors.append(
                        f"Duplicate 'sha256' hash in frozen baseline: '{norm_hash}'."
                    )
                else:
                    seen_hashes.add(norm_hash)

    if _is_non_bool_int(exp_count) and exp_count > 0 and exp_count != len(docs):
        errors.append(
            f"Inconsistent 'expected_document_count': expected {exp_count}, found {len(docs)} records."
        )
    if (
        _is_non_bool_int(exp_total_size)
        and exp_total_size > 0
        and all_sizes_valid
        and exp_total_size != computed_size_sum
    ):
        errors.append(
            f"Inconsistent 'expected_total_size_bytes': expected {exp_total_size}, "
            f"sum of document sizes is {computed_size_sum}."
        )

    return errors


def verify_against_frozen_baseline(
    manifest: dict[str, Any],
    baseline_path: Path,
) -> dict[str, Any]:
    """Compare a generated manifest against the frozen benchmark corpus baseline.

    Strictly validates baseline schema first, then detects missing documents,
    unexpected documents, modified contents (hash/size), filename or relative-path
    changes, and ID mismatches without mutating the baseline.
    """
    b_path = Path(baseline_path)
    errors: list[str] = []

    try:
        if not b_path.exists():
            return {
                "baseline_checked": True,
                "baseline_valid": False,
                "baseline_status": "BASELINE_MISSING",
                "benchmark_corpus_ready": False,
                "expected_document_count": 0,
                "actual_document_count": manifest.get("document_count", 0),
                "missing_documents": [],
                "unexpected_documents": [],
                "modified_documents": [],
                "filename_or_path_changes": [],
                "document_id_mismatches": [],
                "errors": [f"Frozen corpus baseline not found: {b_path.as_posix()}"],
            }
        baseline = json.loads(b_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {
            "baseline_checked": True,
            "baseline_valid": False,
            "baseline_status": "BASELINE_UNREADABLE_OR_INVALID",
            "benchmark_corpus_ready": False,
            "expected_document_count": 0,
            "actual_document_count": manifest.get("document_count", 0),
            "missing_documents": [],
            "unexpected_documents": [],
            "modified_documents": [],
            "filename_or_path_changes": [],
            "document_id_mismatches": [],
            "errors": [f"Unable to load frozen corpus baseline ({type(exc).__name__})."],
        }

    schema_errors = validate_frozen_baseline_schema(baseline)
    if schema_errors:
        return {
            "baseline_checked": True,
            "baseline_valid": False,
            "baseline_schema_version": (
                baseline.get("baseline_schema_version")
                if isinstance(baseline, dict)
                else None
            ),
            "baseline_status": "BASELINE_INVALID_SCHEMA",
            "benchmark_corpus_ready": False,
            "expected_document_count": 0,
            "actual_document_count": manifest.get("document_count", 0),
            "missing_documents": [],
            "unexpected_documents": [],
            "modified_documents": [],
            "filename_or_path_changes": [],
            "document_id_mismatches": [],
            "errors": schema_errors,
        }

    expected_docs: list[dict[str, Any]] = baseline["documents"]
    actual_docs: list[dict[str, Any]] = manifest.get("documents", [])

    expected_by_name = {d["filename"]: d for d in expected_docs}
    actual_by_name = {d["filename"]: d for d in actual_docs if isinstance(d, dict) and "filename" in d}
    actual_by_hash: dict[str, list[dict[str, Any]]] = {}
    for doc in actual_docs:
        if not isinstance(doc, dict):
            continue
        h = doc.get("sha256")
        if isinstance(h, str) and h:
            actual_by_hash.setdefault(h.lower(), []).append(doc)

    missing_documents: list[dict[str, Any]] = []
    unexpected_documents: list[dict[str, Any]] = []
    modified_documents: list[dict[str, Any]] = []
    filename_or_path_changes: list[dict[str, Any]] = []
    document_id_mismatches: list[dict[str, Any]] = []

    matched_actual_names: set[str] = set()

    for exp in expected_docs:
        exp_name = exp["filename"]
        exp_id = exp["document_id"]
        exp_rel = exp["relative_path"]
        exp_size = exp["size_bytes"]
        exp_hash = exp["sha256"].lower()

        if exp_name in actual_by_name:
            act = actual_by_name[exp_name]
            matched_actual_names.add(exp_name)

            if act.get("relative_path") != exp_rel:
                filename_or_path_changes.append(
                    {
                        "expected_filename": exp_name,
                        "expected_relative_path": exp_rel,
                        "actual_relative_path": act.get("relative_path"),
                    }
                )
            act_hash = act.get("sha256")
            act_hash_norm = act_hash.lower() if isinstance(act_hash, str) else None
            if act.get("size_bytes") != exp_size or act_hash_norm != exp_hash:
                modified_documents.append(
                    {
                        "document_id": exp_id,
                        "filename": exp_name,
                        "expected_size_bytes": exp_size,
                        "actual_size_bytes": act.get("size_bytes"),
                        "expected_sha256": exp_hash,
                        "actual_sha256": act_hash,
                    }
                )
            elif act.get("document_id") != exp_id:
                document_id_mismatches.append(
                    {
                        "filename": exp_name,
                        "expected_document_id": exp_id,
                        "actual_document_id": act.get("document_id"),
                    }
                )
        else:
            # Check if the exact content exists under a renamed filename/path.
            rehomed = actual_by_hash.get(exp_hash, [])
            if rehomed:
                for candidate in rehomed:
                    matched_actual_names.add(candidate["filename"])
                    filename_or_path_changes.append(
                        {
                            "expected_document_id": exp_id,
                            "expected_filename": exp_name,
                            "expected_relative_path": exp_rel,
                            "actual_filename": candidate["filename"],
                            "actual_relative_path": candidate.get("relative_path"),
                            "reason": "FILE_RENAMED_OR_MOVED",
                        }
                    )
            else:
                missing_documents.append(
                    {
                        "document_id": exp_id,
                        "filename": exp_name,
                        "relative_path": exp_rel,
                        "expected_sha256": exp_hash,
                    }
                )

    for act in actual_docs:
        if not isinstance(act, dict) or "filename" not in act:
            continue
        if act["filename"] not in matched_actual_names and act["filename"] not in expected_by_name:
            unexpected_documents.append(
                {
                    "document_id": act.get("document_id"),
                    "filename": act["filename"],
                    "relative_path": act.get("relative_path"),
                    "sha256": act.get("sha256"),
                }
            )

    for entry in manifest.get("unexpected_entries", []):
        unexpected_documents.append(
            {
                "filename": entry.get("name"),
                "reason": entry.get("reason"),
                "detail": entry.get("detail"),
            }
        )

    expected_count = baseline["expected_document_count"]
    expected_total_bytes = baseline["expected_total_size_bytes"]

    if manifest.get("document_count") != expected_count:
        errors.append(
            f"Document count mismatch: expected {expected_count}, got {manifest.get('document_count')}."
        )
    if manifest.get("total_size_bytes") != expected_total_bytes:
        errors.append(
            f"Total byte size mismatch: expected {expected_total_bytes}, got {manifest.get('total_size_bytes')}."
        )
    if not manifest.get("corpus_preliminary_ready", False):
        errors.append("Generic preliminary corpus checks did not pass.")

    benchmark_ready = (
        bool(manifest.get("corpus_preliminary_ready", False))
        and manifest.get("document_count") == expected_count
        and manifest.get("total_size_bytes") == expected_total_bytes
        and len(missing_documents) == 0
        and len(unexpected_documents) == 0
        and len(modified_documents) == 0
        and len(filename_or_path_changes) == 0
        and len(document_id_mismatches) == 0
    )

    return {
        "baseline_checked": True,
        "baseline_valid": True,
        "baseline_schema_version": baseline.get("baseline_schema_version"),
        "baseline_status": "MATCHED" if benchmark_ready else "MISMATCH_DETECTED",
        "benchmark_corpus_ready": benchmark_ready,
        "expected_document_count": expected_count,
        "actual_document_count": manifest.get("document_count", 0),
        "expected_total_size_bytes": expected_total_bytes,
        "actual_total_size_bytes": manifest.get("total_size_bytes", 0),
        "missing_documents": missing_documents,
        "unexpected_documents": unexpected_documents,
        "modified_documents": modified_documents,
        "filename_or_path_changes": filename_or_path_changes,
        "document_id_mismatches": document_id_mismatches,
        "errors": errors,
    }


def create_frozen_baseline(
    existing_manifest_path: Path,
    raw_dir: Path,
    output_baseline_path: Path,
    workspace_root: Path | None = None,
    overwrite: bool = False,
    approved_baseline_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify current `raw_dir` matches `existing_manifest_path` and safely create a frozen baseline.

    Validates destination containment (`configs/` or authorized test directory),
    rejects raw paths, workspace escapes, symlinks/junctions, non-`.json` names,
    and unrelated existing files (even when `overwrite=True`), prevents accidental
    replacement when `overwrite=False`, and publishes atomically via a temp file.
    """
    resolved_target = resolve_safe_baseline_output_path(
        output_baseline_path=output_baseline_path,
        approved_baseline_dir=approved_baseline_dir,
        workspace_root=workspace_root,
        raw_dir=raw_dir,
        overwrite=overwrite,
    )

    existing_manifest = json.loads(
        Path(existing_manifest_path).read_text(encoding="utf-8")
    )
    current_manifest = build_manifest(raw_dir=raw_dir, workspace_root=workspace_root)
    if not current_manifest["corpus_preliminary_ready"]:
        raise ValueError(
            "Current raw corpus failed preliminary validation; refusing to create frozen baseline."
        )

    expected_docs = {d["filename"]: d for d in existing_manifest.get("documents", [])}
    actual_docs = {d["filename"]: d for d in current_manifest.get("documents", [])}

    discrepancies: list[str] = []
    if set(expected_docs.keys()) != set(actual_docs.keys()):
        discrepancies.append("Filename set in data/raw/ does not match existing manifest.")

    for name, exp in expected_docs.items():
        act = actual_docs.get(name)
        if not act:
            discrepancies.append(f"Missing expected document '{name}'.")
            continue
        if act["sha256"] != exp["sha256"]:
            discrepancies.append(f"SHA-256 mismatch for '{name}'.")
        if act["size_bytes"] != exp["size_bytes"]:
            discrepancies.append(f"Size mismatch for '{name}'.")
        if act["document_id"] != exp["document_id"]:
            discrepancies.append(f"Document ID mismatch for '{name}'.")
        if act["relative_path"] != exp["relative_path"]:
            discrepancies.append(f"Relative path mismatch for '{name}'.")

    if discrepancies:
        raise ValueError(
            "Discrepancy between current files and existing M01 manifest: "
            + "; ".join(discrepancies)
        )

    baseline = {
        "baseline_schema_version": BASELINE_SCHEMA_VERSION,
        "baseline_name": "documind_ai_10_pdf_benchmark_corpus",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "source_manifest_schema_version": existing_manifest.get("schema_version"),
        "corpus_directory": current_manifest["corpus_directory"],
        "expected_document_count": len(actual_docs),
        "expected_total_size_bytes": current_manifest["total_size_bytes"],
        "documents": [
            {
                "document_id": doc["document_id"],
                "filename": doc["filename"],
                "relative_path": doc["relative_path"],
                "size_bytes": doc["size_bytes"],
                "sha256": doc["sha256"],
            }
            for doc in current_manifest["documents"]
        ],
    }

    _atomic_write_json(baseline, resolved_target)
    return baseline


def build_manifest(
    raw_dir: Path,
    workspace_root: Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    baseline_path: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Validate `raw_dir` sequentially and assemble the provenance manifest dict."""
    raw_path = Path(raw_dir)
    effective_project_root = project_root if project_root is not None else workspace_root
    records, unexpected_entries = validate_corpus(
        raw_dir=raw_path,
        workspace_root=workspace_root,
        chunk_size=chunk_size,
        project_root=effective_project_root,
    )

    resolved_raw = raw_path.resolve(strict=False)
    if workspace_root is not None:
        resolved_root = Path(workspace_root).resolve(strict=False)
        corpus_rel = (
            resolved_raw.relative_to(resolved_root).as_posix()
            if resolved_raw.is_relative_to(resolved_root)
            else raw_path.name
        )
    else:
        corpus_rel = raw_path.as_posix()

    # Collect explicit document ID collision diagnostics across all records.
    seen_ids: dict[str, str] = {}
    id_collisions: list[dict[str, str]] = []
    for item in records:
        doc_id = item["document_id"]
        if doc_id in seen_ids:
            id_collisions.append(
                {
                    "document_id": doc_id,
                    "existing_relative_path": seen_ids[doc_id],
                    "colliding_relative_path": item["relative_path"],
                }
            )
        else:
            seen_ids[doc_id] = item["relative_path"]

    total_size = sum(item["size_bytes"] for item in records)
    passed_count = sum(
        1 for item in records if item["validation_status"] == "PASSED_PRELIMINARY"
    )
    warning_count = sum(
        1 for item in records if item["validation_status"] == "WARNING_PRELIMINARY"
    )
    failed_count = sum(
        1 for item in records if item["validation_status"] == "FAILED_PRELIMINARY"
    )
    duplicate_count = sum(
        1 for item in records if item["duplicate_status"] == "EXACT_DUPLICATE"
    )
    missing_end_marker_count = sum(
        1 for item in records if not item["pdf_end_marker_found"]
    )

    corpus_preliminary_ready = (
        len(records) > 0
        and failed_count == 0
        and warning_count == 0
        and missing_end_marker_count == 0
        and duplicate_count == 0
        and len(id_collisions) == 0
        and len(unexpected_entries) == 0
    )

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_directory": corpus_rel,
        "document_count": len(records),
        "total_size_bytes": total_size,
        "passed_preliminary_count": passed_count,
        "warning_count": warning_count,
        "failed_count": failed_count,
        "duplicate_count": duplicate_count,
        "id_collision_count": len(id_collisions),
        "id_collisions": id_collisions,
        "unexpected_entries_count": len(unexpected_entries),
        "unexpected_entries": unexpected_entries,
        "corpus_preliminary_ready": corpus_preliminary_ready,
        "benchmark_corpus_ready": None,
        "benchmark_baseline_verification": None,
        "verification_scope_note": (
            "Preliminary structural validation and SHA-256 cryptographic baseline only. "
            "Full PDF parsing, text extraction quality, OCR needs, and license verification "
            "are NOT verified in M01."
        ),
        "documents": records,
    }

    if baseline_path is not None:
        baseline_result = verify_against_frozen_baseline(manifest, baseline_path)
        manifest["benchmark_baseline_verification"] = baseline_result
        manifest["benchmark_corpus_ready"] = baseline_result["benchmark_corpus_ready"]

    return manifest


def _is_recognized_manifest_file(path: Path) -> bool:
    """Return True if an existing file is a recognized DocuMind JSON manifest."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return (
        isinstance(data, dict)
        and "schema_version" in data
        and isinstance(data.get("documents"), list)
        and "corpus_directory" in data
    )


def _is_recognized_baseline_file(path: Path) -> bool:
    """Return True if an existing file is a recognized DocuMind frozen baseline JSON."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return (
        isinstance(data, dict)
        and "baseline_schema_version" in data
        and isinstance(data.get("documents"), list)
        and "expected_document_count" in data
    )


def _resolve_safe_json_output_path(
    output_path: Path,
    *,
    default_approved_subdir: Path,
    approved_output_dir: Path | None,
    workspace_root: Path | None,
    raw_dir: Path | None,
    label: str,
    error_cls: type[ValueError],
    existing_checker: Any,
) -> Path:
    """Validate and resolve a JSON output destination before mkdir or writing."""
    effective_workspace = (
        Path.cwd() if workspace_root is None else Path(workspace_root)
    ).resolve(strict=False)
    effective_approved = (
        effective_workspace / default_approved_subdir
        if approved_output_dir is None
        else Path(approved_output_dir)
    )
    effective_raw = (
        effective_workspace / "data" / "raw" if raw_dir is None else Path(raw_dir)
    )

    if _is_link_or_reparse_point(effective_approved):
        raise error_cls(
            f"Approved {label} directory '{effective_approved.name}' cannot be a link or reparse point."
        )
    approved_resolved = effective_approved.resolve(strict=False)
    raw_resolved = effective_raw.resolve(strict=False)

    if not approved_resolved.is_relative_to(effective_workspace):
        raise error_cls(
            f"Approved {label} directory must reside inside the project workspace."
        )
    if approved_resolved.is_relative_to(raw_resolved) or raw_resolved.is_relative_to(
        approved_resolved
    ):
        raise error_cls(
            f"Approved {label} directory cannot overlap with raw documents directory."
        )

    candidate = Path(output_path)
    if not candidate.name or candidate.suffix.lower() != ".json" or not candidate.stem:
        raise error_cls(
            f"{label} output filename must be a valid '.json' file, got '{candidate.name}'."
        )
    if candidate.stem.startswith(".") and len(candidate.stem) <= 1:
        raise error_cls(f"Invalid {label} output filename '{candidate.name}'.")

    # Reject symlinks/junctions/reparse points on target or any existing intermediate path.
    lexical_abs = (
        Path(os.path.abspath(candidate))
        if candidate.is_absolute()
        else Path(os.path.abspath(effective_workspace / candidate))
    )
    if _is_link_or_reparse_point(lexical_abs):
        raise error_cls(
            f"{label} output target '{candidate.name}' is a symbolic link, junction, or reparse point."
        )
    for parent in lexical_abs.parents:
        if parent == effective_workspace:
            break
        if _is_link_or_reparse_point(parent):
            raise error_cls(
                f"Output path traverses a symbolic link, junction, or reparse point at '{parent.name}'."
            )

    try:
        resolved_target = (
            candidate if candidate.is_absolute() else effective_workspace / candidate
        ).resolve(strict=False)
    except RuntimeError as exc:
        raise error_cls(
            f"Unable to safely resolve {label} output path '{candidate.name}'."
        ) from exc

    if not resolved_target.is_relative_to(effective_workspace):
        raise error_cls(
            f"{label} output path '{candidate.name}' escapes the project workspace."
        )
    if resolved_target.is_relative_to(raw_resolved):
        raise error_cls(
            f"Refusing to write {label} inside raw document directory '{raw_resolved.name}'."
        )
    if not resolved_target.is_relative_to(approved_resolved):
        raise error_cls(
            f"{label} output path '{candidate.name}' must reside inside approved directory '{approved_resolved.name}'."
        )
    if resolved_target == approved_resolved:
        raise error_cls(
            f"{label} output path resolves to a directory rather than a JSON file."
        )

    if resolved_target.exists():
        if _is_link_or_reparse_point(resolved_target) or not resolved_target.is_file():
            raise error_cls(
                f"Refusing to overwrite non-regular destination '{resolved_target.name}'."
            )
        if not existing_checker(resolved_target):
            raise error_cls(
                f"Refusing to overwrite unrelated existing file '{resolved_target.name}'."
            )

    return resolved_target


def resolve_safe_manifest_output_path(
    output_path: Path,
    approved_output_dir: Path | None = None,
    workspace_root: Path | None = None,
    raw_dir: Path | None = None,
) -> Path:
    """Validate and resolve a manifest output destination before creating directories or writing."""
    return _resolve_safe_json_output_path(
        output_path=output_path,
        default_approved_subdir=DEFAULT_APPROVED_OUTPUT_DIR,
        approved_output_dir=approved_output_dir,
        workspace_root=workspace_root,
        raw_dir=raw_dir,
        label="Manifest",
        error_cls=ManifestWriteError,
        existing_checker=_is_recognized_manifest_file,
    )


def resolve_safe_baseline_output_path(
    output_baseline_path: Path,
    approved_baseline_dir: Path | None = None,
    workspace_root: Path | None = None,
    raw_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Validate and resolve a frozen baseline destination before creating directories or writing.

    Never allows overwriting unrelated files even when `overwrite=True`, and
    prevents accidental replacement of an existing frozen baseline unless
    `overwrite=True`.
    """
    resolved_target = _resolve_safe_json_output_path(
        output_path=output_baseline_path,
        default_approved_subdir=DEFAULT_APPROVED_BASELINE_DIR,
        approved_output_dir=approved_baseline_dir,
        workspace_root=workspace_root,
        raw_dir=raw_dir,
        label="Frozen baseline",
        error_cls=BaselineWriteError,
        existing_checker=_is_recognized_baseline_file,
    )
    if resolved_target.exists() and not overwrite:
        raise FileExistsError(
            f"Frozen baseline already exists and will not be overwritten silently: {resolved_target.name}"
        )
    return resolved_target


def _atomic_write_json(payload: dict[str, Any], resolved_target: Path) -> Path:
    """Atomically write `payload` to `resolved_target` via temp file + `os.replace`."""
    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(resolved_target.parent),
            prefix=f".{resolved_target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_handle:
            tmp_path = Path(tmp_handle.name)
            json.dump(payload, tmp_handle, indent=2, ensure_ascii=False)
            tmp_handle.write("\n")
            tmp_handle.flush()
            os.fsync(tmp_handle.fileno())
        os.replace(tmp_path, resolved_target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return resolved_target


def write_manifest(
    manifest: dict[str, Any],
    output_path: Path,
    approved_output_dir: Path | None = None,
    workspace_root: Path | None = None,
    raw_dir: Path | None = None,
) -> Path:
    """Validate destination path and atomically write `manifest` as UTF-8 JSON."""
    resolved_target = resolve_safe_manifest_output_path(
        output_path=output_path,
        approved_output_dir=approved_output_dir,
        workspace_root=workspace_root,
        raw_dir=raw_dir,
    )
    return _atomic_write_json(manifest, resolved_target)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for validating raw PDFs and generating the JSON manifest."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Validate raw PDF documents and generate a provenance manifest."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Approved directory containing raw PDF files (default: data/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_APPROVED_OUTPUT_DIR / DEFAULT_MANIFEST_FILENAME,
        help="Destination JSON path inside data/processed/.",
    )
    parser.add_argument(
        "--approved-output-dir",
        type=Path,
        default=None,
        help="Approved generated-data output directory (default: <workspace>/data/processed).",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path.cwd(),
        help="Workspace root for computing portable relative paths and containment.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help="Frozen benchmark corpus baseline JSON path (default: configs/frozen_corpus_baseline.json).",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip frozen benchmark corpus check (generic corpus validation mode).",
    )
    args = parser.parse_args(argv)

    baseline_arg = None if args.no_baseline else args.baseline

    try:
        manifest = build_manifest(
            raw_dir=args.raw_dir,
            workspace_root=args.workspace_root,
            baseline_path=baseline_arg,
        )
        write_manifest(
            manifest,
            output_path=args.output,
            approved_output_dir=args.approved_output_dir,
            workspace_root=args.workspace_root,
            raw_dir=args.raw_dir,
        )
    except (OSError, PathSecurityError, ManifestWriteError) as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    baseline_summary = ""
    if manifest["benchmark_corpus_ready"] is not None:
        b_status = manifest["benchmark_baseline_verification"]["baseline_status"]
        baseline_summary = (
            f" Benchmark ready: {manifest['benchmark_corpus_ready']} ({b_status})."
        )

    print(
        f"Validated {manifest['document_count']} PDFs "
        f"({manifest['total_size_bytes']} bytes). "
        f"Passed: {manifest['passed_preliminary_count']}, "
        f"Warnings: {manifest['warning_count']}, "
        f"Failed: {manifest['failed_count']}, "
        f"Duplicates: {manifest['duplicate_count']}, "
        f"ID collisions: {manifest['id_collision_count']}, "
        f"Unexpected entries: {manifest['unexpected_entries_count']}. "
        f"Preliminary ready: {manifest['corpus_preliminary_ready']}."
        f"{baseline_summary}"
    )

    if not manifest["corpus_preliminary_ready"]:
        return 1
    if manifest["benchmark_corpus_ready"] is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
