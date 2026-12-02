"""Configuration validation, safe output resolution, chunk schema contracts, and provenance builders."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

from app.ingestion.document_validator import (
    DEFAULT_CHUNK_SIZE,
    PathSecurityError,
    _atomic_write_json,
    _is_link_or_reparse_point,
    _is_non_bool_int,
    calculate_sha256,
)
from app.preprocessing.pipeline_validator import (
    _resolve_inside_workspace,
    _resolve_workspace_root,
    _safe_rel_posix,
)
from app.preprocessing.text_preprocessor import (
    recover_original_span,
    validate_offset_mapping,
)

CHUNKING_SCHEMA_VERSION = "1.0.0"
CHUNKING_CONFIG_VERSION = "1.0.0"
MEASUREMENT_UNIT_CODEPOINTS = "unicode_codepoints"

STRATEGY_FIXED_SIZE = "fixed_size"
STRATEGY_FIXED_SIZE_OVERLAP = "fixed_size_overlap"
STRATEGY_RECURSIVE = "recursive"
STRATEGY_SEMANTIC = "semantic"
APPROVED_STRATEGIES = frozenset(
    {STRATEGY_FIXED_SIZE, STRATEGY_FIXED_SIZE_OVERLAP, STRATEGY_RECURSIVE}
)
SEMANTIC_ALGORITHM_IMPLEMENTATION_VERSION = "1.1.0"
SEMANTIC_IDENTITY_SCHEMA_VERSION = "2.0.0"
SEMANTIC_VALID_EXECUTION_STATUSES = frozenset({"NOT_CONFIGURED", "MOCK_ONLY", "CONFIGURED"})
SEMANTIC_REQUIRED_RECORD_FIELDS = frozenset(
    {
        "algorithm_configuration_sha256",
        "embedding_provider_id",
        "embedding_model_id",
        "embedding_model_revision",
        "embedding_dimension",
        "embedding_provider_fingerprint",
        "semantic_execution_fingerprint",
        "is_mock_embedding",
        "embedding_provider_status",
        "semantic_boundary_reason",
        "actual_overlap_with_previous",
    }
)
OVERLAP_POLICY_COMPLETE_UNITS = "complete_units_up_to_target"
CANONICAL_RECURSIVE_SEPARATORS = (
    "paragraph_boundary",
    "line_boundary",
    "sentence_boundary",
    "word_whitespace_boundary",
    "character_fallback",
)

EVIDENCE_STATUS_EXACT_DIRECT = "EXACT_DIRECT_OFFSET"
EVIDENCE_STATUS_EXACT_SHIFTED = "EXACT_SHIFTED_SPAN"
EVIDENCE_STATUS_CONSERVATIVE_COVERING = "CONSERVATIVE_COVERING_RANGE"
VALID_EVIDENCE_STATUSES = frozenset(
    {
        EVIDENCE_STATUS_EXACT_DIRECT,
        EVIDENCE_STATUS_EXACT_SHIFTED,
        EVIDENCE_STATUS_CONSERVATIVE_COVERING,
    }
)

CHUNKING_ARTIFACT_VERIFIED = "CHUNKING_ARTIFACT_VERIFIED"
CHUNKING_ARTIFACT_NOT_READY = "CHUNKING_ARTIFACT_NOT_READY"

DEFAULT_CHUNKING_CONFIG_PATH = Path("configs") / "chunking_config.json"
DEFAULT_RAW_DIR = Path("data") / "raw"
DEFAULT_EXTRACTED_DIR = Path("data") / "processed" / "extracted"
DEFAULT_PREPROCESSED_DIR = Path("data") / "processed" / "preprocessed"
DEFAULT_APPROVED_CHUNKS_DIR = Path("data") / "processed" / "chunks"
DEFAULT_APPROVED_REPORTS_DIR = Path("reports")

DEFAULT_BASELINE_PATH = Path("configs") / "frozen_corpus_baseline.json"
DEFAULT_DOCUMENT_MANIFEST_PATH = Path("data") / "processed" / "document_manifest.json"
DEFAULT_EXTRACTED_PAGES_PATH = DEFAULT_EXTRACTED_DIR / "extracted_pages.jsonl"
DEFAULT_EXTRACTION_MANIFEST_PATH = DEFAULT_EXTRACTED_DIR / "extraction_manifest.json"
DEFAULT_PREPROCESSING_CONFIG_PATH = Path("configs") / "preprocessing_config.json"
DEFAULT_PREPROCESSED_PAGES_PATH = DEFAULT_PREPROCESSED_DIR / "preprocessed_pages.jsonl"
DEFAULT_PREPROCESSING_MANIFEST_PATH = DEFAULT_PREPROCESSED_DIR / "preprocessing_manifest.json"
DEFAULT_QUALITY_REPORT_PATH = DEFAULT_PREPROCESSED_DIR / "text_quality_report.json"
DEFAULT_DATA_READINESS_REPORT_PATH = Path("reports") / "M02_DATA_READINESS_REPORT.json"
DEFAULT_COMPARISON_REPORT_PATH = Path("reports") / "M03-A_CHUNKING_COMPARISON.json"
DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH = Path("configs") / "recursive_chunking_config.json"
DEFAULT_RECURSIVE_COMPARISON_REPORT_PATH = Path("reports") / "M03-B_CHUNKING_COMPARISON.json"

PROTECTED_UPSTREAM_FILENAMES = frozenset(
    {
        "document_manifest.json",
        "frozen_corpus_baseline.json",
        "extracted_pages.jsonl",
        "extraction_manifest.json",
        "preprocessing_config.json",
        "preprocessed_pages.jsonl",
        "preprocessing_manifest.json",
        "text_quality_report.json",
        "chunking_config.json",
        "recursive_chunking_config.json",
        "M02_DATA_READINESS_REPORT.json",
    }
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SAFE_SUBDIR_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_CHUNK_FIELDS = frozenset(
    {
        "chunk_id",
        "chunking_schema_version",
        "chunking_config_version",
        "configuration_id",
        "configuration_sha256",
        "chunking_config_file_sha256",
        "chunking_strategy",
        "chunk_size",
        "chunk_overlap",
        "step_size",
        "measurement_unit",
        "cross_page_chunking",
        "chunk_index_within_page",
        "total_chunks_in_page",
        "document_id",
        "page_id",
        "filename",
        "relative_path",
        "source_sha256",
        "page_number",
        "page_number_basis",
        "total_document_pages",
        "title",
        "title_verification_status",
        "document_type",
        "publication_identifier",
        "source_url",
        "source_verification_status",
        "license_status",
        "chunk_text",
        "chunk_text_sha256",
        "cleaned_page_text_sha256",
        "original_page_text_sha256",
        "cleaned_start_offset",
        "cleaned_end_offset",
        "offset_convention",
        "original_start_offset",
        "original_end_offset",
        "original_evidence_spans",
        "evidence_mapping_status",
        "evidence_mapping_note",
        "character_count",
        "non_whitespace_character_count",
        "word_count",
        "is_empty_or_whitespace",
        "preprocessing_status",
        "quality_warnings",
        "has_inherited_quality_warnings",
    }
)


class ChunkingError(RuntimeError):
    """Base error for chunking pipeline failures and integrity rejections."""


class ChunkingConfigError(ChunkingError, ValueError):
    """Raised when chunking configuration fails strict schema or type validation."""


class ChunkingWriteError(ChunkingError, OSError):
    """Raised when an output destination is unsafe or atomic artifact publication fails."""


def sha256_text(text: str) -> str:
    """Compute lowercase hexadecimal SHA-256 of UTF-8 encoded Unicode text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_configuration_sha256(
    cfg: dict[str, Any],
    *,
    schema_version: str = CHUNKING_SCHEMA_VERSION,
) -> str:
    """Compute a canonical SHA-256 fingerprint for a single validated chunk configuration."""
    canonical_payload: dict[str, Any] = {
        "chunking_schema_version": schema_version,
        "configuration_id": cfg["configuration_id"],
        "strategy": cfg["strategy"],
        "chunk_size": cfg["chunk_size"],
        "chunk_overlap": cfg["chunk_overlap"],
        "measurement_unit": cfg["measurement_unit"],
        "cross_page_chunking": cfg["cross_page_chunking"],
    }
    if cfg["strategy"] == STRATEGY_RECURSIVE:
        canonical_payload["overlap_policy"] = cfg["overlap_policy"]
        canonical_payload["separator_hierarchy"] = [
            entry["name"] if isinstance(entry, dict) else entry
            for entry in cfg["separator_hierarchy"]
        ]
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_single_chunk_configuration(
    raw_cfg: Any,
    *,
    schema_version: str = CHUNKING_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Validate one chunking configuration object against strict M03-A rules."""
    if not isinstance(raw_cfg, dict):
        raise ChunkingConfigError("Each chunking configuration entry must be a JSON object.")

    required_keys = {
        "configuration_id",
        "strategy",
        "chunk_size",
        "chunk_overlap",
        "measurement_unit",
        "cross_page_chunking",
    }
    missing = sorted(required_keys - set(raw_cfg.keys()))
    if missing:
        raise ChunkingConfigError(
            f"Chunking configuration is missing required key(s): {missing}."
        )

    config_id = raw_cfg["configuration_id"]
    if not isinstance(config_id, str) or not _SAFE_ID_RE.fullmatch(config_id):
        raise ChunkingConfigError(
            f"Invalid configuration_id {config_id!r}; expected safe alphanumeric/underscore ID."
        )

    strategy = raw_cfg["strategy"]
    if not isinstance(strategy, str) or strategy not in APPROVED_STRATEGIES:
        raise ChunkingConfigError(
            f"Unsupported strategy {strategy!r} for '{config_id}'; allowed: {sorted(APPROVED_STRATEGIES)}."
        )

    chunk_size = raw_cfg["chunk_size"]
    chunk_overlap = raw_cfg["chunk_overlap"]
    if not _is_non_bool_int(chunk_size):
        raise ChunkingConfigError(
            f"Configuration '{config_id}' chunk_size must be a non-boolean integer, got {type(chunk_size).__name__}."
        )
    if not _is_non_bool_int(chunk_overlap):
        raise ChunkingConfigError(
            f"Configuration '{config_id}' chunk_overlap must be a non-boolean integer, got {type(chunk_overlap).__name__}."
        )
    if chunk_size <= 0:
        raise ChunkingConfigError(
            f"Configuration '{config_id}' chunk_size must be > 0, got {chunk_size}."
        )
    if chunk_overlap < 0:
        raise ChunkingConfigError(
            f"Configuration '{config_id}' chunk_overlap must be >= 0, got {chunk_overlap}."
        )
    if chunk_overlap >= chunk_size:
        raise ChunkingConfigError(
            f"Configuration '{config_id}' requires chunk_overlap < chunk_size "
            f"(got chunk_overlap={chunk_overlap}, chunk_size={chunk_size})."
        )
    if strategy == STRATEGY_FIXED_SIZE and chunk_overlap != 0:
        raise ChunkingConfigError(
            f"Configuration '{config_id}' with strategy '{STRATEGY_FIXED_SIZE}' must have chunk_overlap=0, got {chunk_overlap}."
        )
    if strategy == STRATEGY_FIXED_SIZE_OVERLAP and chunk_overlap == 0:
        raise ChunkingConfigError(
            f"Configuration '{config_id}' with strategy '{STRATEGY_FIXED_SIZE_OVERLAP}' must have chunk_overlap > 0."
        )

    unit = raw_cfg["measurement_unit"]
    if unit != MEASUREMENT_UNIT_CODEPOINTS:
        raise ChunkingConfigError(
            f"Configuration '{config_id}' measurement_unit must be '{MEASUREMENT_UNIT_CODEPOINTS}', got {unit!r}."
        )

    cross_page = raw_cfg["cross_page_chunking"]
    if not isinstance(cross_page, bool) or cross_page is not False:
        raise ChunkingConfigError(
            f"Configuration '{config_id}' cross_page_chunking must be boolean false."
        )

    validated = dict(raw_cfg)
    if strategy == STRATEGY_RECURSIVE:
        overlap_policy = raw_cfg.get("overlap_policy")
        if overlap_policy != OVERLAP_POLICY_COMPLETE_UNITS:
            raise ChunkingConfigError(
                f"Recursive configuration '{config_id}' overlap_policy must be "
                f"'{OVERLAP_POLICY_COMPLETE_UNITS}', got {overlap_policy!r}."
            )
        sep_hierarchy = raw_cfg.get("separator_hierarchy")
        if not isinstance(sep_hierarchy, list) or len(sep_hierarchy) != len(CANONICAL_RECURSIVE_SEPARATORS):
            raise ChunkingConfigError(
                f"Recursive configuration '{config_id}' separator_hierarchy must define all "
                f"{len(CANONICAL_RECURSIVE_SEPARATORS)} canonical separator levels."
            )
        names_seen: list[str] = []
        for idx, item in enumerate(sep_hierarchy, start=1):
            if isinstance(item, str):
                sep_name = item
            elif isinstance(item, dict) and isinstance(item.get("name"), str):
                sep_name = item["name"]
                if "level" in item and (not _is_non_bool_int(item["level"]) or item["level"] != idx):
                    raise ChunkingConfigError(
                        f"Recursive separator level mismatch at index {idx}: got {item.get('level')!r}."
                    )
            else:
                raise ChunkingConfigError(
                    f"Recursive separator_hierarchy item {idx} must be a dict with 'name' or a string."
                )
            names_seen.append(sep_name)
        if tuple(names_seen) != CANONICAL_RECURSIVE_SEPARATORS:
            raise ChunkingConfigError(
                f"Recursive separator_hierarchy order for '{config_id}' must equal "
                f"{list(CANONICAL_RECURSIVE_SEPARATORS)}, got {names_seen}."
            )
        validated["step_size"] = None
    else:
        validated["step_size"] = chunk_size - chunk_overlap

    output_subdir = raw_cfg.get("output_subdir", config_id.lower())
    if not isinstance(output_subdir, str) or not _SAFE_SUBDIR_RE.fullmatch(output_subdir):
        raise ChunkingConfigError(
            f"Configuration '{config_id}' output_subdir {output_subdir!r} must be a safe directory name."
        )

    validated["output_subdir"] = output_subdir
    validated["configuration_sha256"] = compute_configuration_sha256(
        validated,
        schema_version=schema_version,
    )
    return validated


def load_and_validate_chunking_config(
    config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
    *,
    workspace_root: Path | None = None,
) -> tuple[dict[str, Any], str, Path]:
    """Safely load, hash, and strictly validate ``configs/chunking_config.json``."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    try:
        resolved_cfg = _resolve_inside_workspace(
            config_path, workspace_resolved, label="Chunking config"
        )
    except PathSecurityError as exc:
        raise ChunkingConfigError(str(exc)) from exc

    if not resolved_cfg.exists() or _is_link_or_reparse_point(resolved_cfg) or not resolved_cfg.is_file():
        raise ChunkingConfigError(f"Chunking config file is missing or unsafe: {resolved_cfg.name}")

    try:
        cfg_file_sha = calculate_sha256(resolved_cfg, chunk_size=DEFAULT_CHUNK_SIZE)
        raw_data = json.loads(resolved_cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ChunkingConfigError(
            f"Unable to read valid UTF-8 JSON chunking config ({type(exc).__name__}): {exc}"
        ) from exc

    if not isinstance(raw_data, dict):
        raise ChunkingConfigError("Chunking configuration root JSON must be an object.")

    schema_ver = raw_data.get("chunking_schema_version")
    alias_schema_ver = raw_data.get("schema_version")
    if schema_ver is None and alias_schema_ver is not None:
        schema_ver = alias_schema_ver
    elif schema_ver is not None and alias_schema_ver is not None and schema_ver != alias_schema_ver:
        raise ChunkingConfigError(
            f"Conflicting chunking_schema_version ({schema_ver!r}) and schema_version ({alias_schema_ver!r})."
        )
    cfg_ver = raw_data.get("chunking_config_version") or raw_data.get("schema_version")
    if schema_ver != CHUNKING_SCHEMA_VERSION:
        raise ChunkingConfigError(
            f"Unsupported chunking_schema_version {schema_ver!r}; expected {CHUNKING_SCHEMA_VERSION!r}."
        )
    if not isinstance(cfg_ver, str) or not cfg_ver.strip():
        raise ChunkingConfigError("chunking_config_version must be a non-empty string.")

    configs_raw = raw_data.get("configurations")
    if not isinstance(configs_raw, list) or not configs_raw:
        raise ChunkingConfigError("configurations must be a non-empty list of chunking configs.")

    validated_list: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_subdirs: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for entry in configs_raw:
        validated = validate_single_chunk_configuration(entry, schema_version=schema_ver)
        cid = validated["configuration_id"]
        sub = validated["output_subdir"]
        if cid in seen_ids:
            raise ChunkingConfigError(f"Duplicate configuration_id detected: {cid!r}.")
        if sub in seen_subdirs:
            raise ChunkingConfigError(f"Duplicate output_subdir detected: {sub!r}.")
        seen_ids.add(cid)
        seen_subdirs.add(sub)
        validated_list.append(validated)
        by_id[cid] = validated

    normalized = dict(raw_data)
    normalized["configurations"] = validated_list
    normalized["configurations_by_id"] = by_id
    return normalized, cfg_file_sha, resolved_cfg


def _is_recognized_chunks_jsonl(candidate: Path) -> bool:
    """Confirm existing JSONL is a genuine DocuMind chunk file before allowing overwrite."""
    try:
        with candidate.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                return (
                    isinstance(obj, dict)
                    and "chunk_id" in obj
                    and "chunking_schema_version" in obj
                    and "configuration_id" in obj
                )
        return True
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False


def _is_recognized_chunking_manifest(candidate: Path) -> bool:
    """Confirm existing JSON is a genuine DocuMind chunking manifest."""
    required = {
        "chunking_schema_version",
        "configuration_id",
        "configuration_sha256",
        "readiness_status",
    }
    try:
        obj = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(obj, dict) and required.issubset(obj.keys())


def _is_recognized_comparison_report(candidate: Path) -> bool:
    """Confirm existing JSON is a genuine DocuMind M03-A comparison report."""
    required = {
        "comparison_schema_version",
        "chunking_schema_version",
        "configurations_compared",
        "structural_metrics_by_configuration",
    }
    try:
        obj = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(obj, dict) and required.issubset(obj.keys())


def _check_safe_dir(path: Path, label: str) -> Path:
    if _is_link_or_reparse_point(path):
        raise ChunkingWriteError(f"{label} directory '{path.name}' cannot be a link or reparse point.")
    return path.resolve(strict=False)


def _resolve_single_chunk_target(
    target_path: Path,
    *,
    expected_suffix: str,
    approved_resolved: Path,
    forbidden_dirs: tuple[tuple[str, Path], ...],
    workspace_resolved: Path,
    overwrite: bool,
    recognized_checker: Any,
    label: str,
) -> Path:
    candidate = Path(target_path)
    if not candidate.name or candidate.suffix.lower() != expected_suffix or not candidate.stem:
        raise ChunkingWriteError(f"{label} filename must end with '{expected_suffix}', got '{candidate.name}'.")
    if candidate.stem.startswith(".") and len(candidate.stem) <= 1:
        raise ChunkingWriteError(f"Invalid {label} filename '{candidate.name}'.")
    if candidate.name in PROTECTED_UPSTREAM_FILENAMES:
        raise ChunkingWriteError(f"Refusing to overwrite protected upstream file '{candidate.name}'.")

    lexical_abs = (
        Path(os.path.abspath(candidate))
        if candidate.is_absolute()
        else Path(os.path.abspath(workspace_resolved / candidate))
    )
    if _is_link_or_reparse_point(lexical_abs):
        raise ChunkingWriteError(f"{label} target '{candidate.name}' cannot be a link or reparse point.")
    for parent in lexical_abs.parents:
        if parent == workspace_resolved:
            break
        if _is_link_or_reparse_point(parent):
            raise ChunkingWriteError(
                f"{label} path traverses a link or reparse point at '{parent.name}'."
            )

    resolved = (
        candidate if candidate.is_absolute() else workspace_resolved / candidate
    ).resolve(strict=False)
    if not resolved.is_relative_to(workspace_resolved):
        raise ChunkingWriteError(f"{label} path '{candidate.name}' escapes workspace root.")
    for f_label, f_dir in forbidden_dirs:
        if resolved.is_relative_to(f_dir):
            raise ChunkingWriteError(f"Refusing to write {label} inside {f_label} directory.")
    if not resolved.is_relative_to(approved_resolved) or resolved == approved_resolved:
        raise ChunkingWriteError(
            f"{label} must resolve to a file inside approved directory '{approved_resolved.name}'."
        )
    if resolved.exists():
        if _is_link_or_reparse_point(resolved) or not resolved.is_file():
            raise ChunkingWriteError(f"Refusing to overwrite non-regular file '{resolved.name}'.")
        if not recognized_checker(resolved):
            raise ChunkingWriteError(
                f"Refusing to overwrite unrelated existing file '{resolved.name}'."
            )
        if not overwrite:
            raise FileExistsError(
                f"{label} already exists and overwrite=False: '{resolved.name}'."
            )
    return resolved


def resolve_safe_chunking_output_paths(
    chunks_jsonl_path: Path,
    manifest_json_path: Path,
    *,
    approved_chunks_dir: Path | None = None,
    raw_dir: Path | None = None,
    extracted_dir: Path | None = None,
    preprocessed_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Validate and resolve chunk JSONL and manifest paths under approved chunk storage."""
    try:
        workspace_resolved = _resolve_workspace_root(workspace_root)
    except PathSecurityError as exc:
        raise ChunkingWriteError(str(exc)) from exc

    approved_raw = workspace_resolved / DEFAULT_APPROVED_CHUNKS_DIR if approved_chunks_dir is None else Path(approved_chunks_dir)
    approved_resolved = _check_safe_dir(approved_raw, "Approved chunks")
    if not approved_resolved.is_relative_to(workspace_resolved):
        raise ChunkingWriteError("Approved chunks directory must reside inside workspace.")

    forbidden: list[tuple[str, Path]] = [
        ("raw", _check_safe_dir(workspace_resolved / DEFAULT_RAW_DIR if raw_dir is None else Path(raw_dir), "Raw")),
        ("extracted M02-B", _check_safe_dir(workspace_resolved / DEFAULT_EXTRACTED_DIR if extracted_dir is None else Path(extracted_dir), "Extracted")),
        ("preprocessed M02-C", _check_safe_dir(workspace_resolved / DEFAULT_PREPROCESSED_DIR if preprocessed_dir is None else Path(preprocessed_dir), "Preprocessed")),
        ("configs", _check_safe_dir(workspace_resolved / "configs", "Configs")),
    ]
    for f_label, f_dir in forbidden:
        if approved_resolved.is_relative_to(f_dir) or f_dir.is_relative_to(approved_resolved):
            raise ChunkingWriteError(f"Approved chunks directory cannot overlap with {f_label} directory.")

    res_jsonl = _resolve_single_chunk_target(
        chunks_jsonl_path,
        expected_suffix=".jsonl",
        approved_resolved=approved_resolved,
        forbidden_dirs=tuple(forbidden),
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_chunks_jsonl,
        label="Chunks JSONL",
    )
    res_manifest = _resolve_single_chunk_target(
        manifest_json_path,
        expected_suffix=".json",
        approved_resolved=approved_resolved,
        forbidden_dirs=tuple(forbidden),
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_chunking_manifest,
        label="Chunking manifest",
    )
    if res_jsonl == res_manifest:
        raise ChunkingWriteError("Chunks JSONL and manifest paths must be distinct.")
    return res_jsonl, res_manifest


def resolve_safe_comparison_report_path(
    output_path: Path = DEFAULT_COMPARISON_REPORT_PATH,
    *,
    approved_reports_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Validate safe output path for ``reports/M03-A_CHUNKING_COMPARISON.json``."""
    try:
        workspace_resolved = _resolve_workspace_root(workspace_root)
    except PathSecurityError as exc:
        raise ChunkingWriteError(str(exc)) from exc

    approved_raw = (
        workspace_resolved / DEFAULT_APPROVED_REPORTS_DIR
        if approved_reports_dir is None
        else Path(approved_reports_dir)
    )
    approved_resolved = _check_safe_dir(approved_raw, "Approved reports")
    if not approved_resolved.is_relative_to(workspace_resolved):
        raise ChunkingWriteError("Approved reports directory must reside inside workspace.")

    forbidden = (
        ("raw", _check_safe_dir(workspace_resolved / DEFAULT_RAW_DIR, "Raw")),
        ("processed", _check_safe_dir(workspace_resolved / "data" / "processed", "Processed")),
        ("configs", _check_safe_dir(workspace_resolved / "configs", "Configs")),
    )
    for f_label, f_dir in forbidden:
        if approved_resolved.is_relative_to(f_dir) or f_dir.is_relative_to(approved_resolved):
            raise ChunkingWriteError(f"Approved reports directory cannot overlap with {f_label} directory.")

    return _resolve_single_chunk_target(
        output_path,
        expected_suffix=".json",
        approved_resolved=approved_resolved,
        forbidden_dirs=forbidden,
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_comparison_report,
        label="Chunking comparison report",
    )


def compute_semantic_execution_fingerprint(
    algorithm_config_sha256: str,
    provider_fingerprint: str,
    *,
    identity_schema_version: str = SEMANTIC_IDENTITY_SCHEMA_VERSION,
) -> str:
    """Compute canonical SHA-256 combining semantic algorithm and provider/model fingerprints."""
    if not isinstance(algorithm_config_sha256, str) or not _SHA256_HEX_RE.fullmatch(algorithm_config_sha256):
        raise ChunkingConfigError(
            f"algorithm_config_sha256 must be 64-char lowercase hex SHA-256, got {algorithm_config_sha256!r}."
        )
    if not isinstance(provider_fingerprint, str) or not _SHA256_HEX_RE.fullmatch(provider_fingerprint):
        raise ChunkingConfigError(
            f"provider_fingerprint must be 64-char lowercase hex SHA-256, got {provider_fingerprint!r}."
        )
    payload = {
        "identity_schema_version": identity_schema_version,
        "algorithm_configuration_sha256": algorithm_config_sha256,
        "embedding_provider_fingerprint": provider_fingerprint,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def generate_chunk_id(
    *,
    document_id: str,
    page_id: str,
    configuration_id: str,
    configuration_sha256: str,
    cleaned_start_offset: int,
    cleaned_end_offset: int,
    chunk_text_sha256: str,
    execution_fingerprint: str | None = None,
) -> str:
    """Generate a deterministic, configuration-isolated (and execution-isolated for semantic) chunk ID.

    When ``execution_fingerprint`` is ``None`` (M03-A / M03-B strategies), preserves the exact
    historical canonical format so none of the 2,297 existing corpus chunk IDs ever change.
    For ``semantic`` execution, binding ``execution_fingerprint`` prevents ID collisions across
    distinct embedding providers, models, revisions, or dimensions.
    """
    if execution_fingerprint is not None:
        canonical = (
            f"{document_id}|{page_id}|{configuration_id}|{configuration_sha256}|"
            f"{execution_fingerprint}|{cleaned_start_offset}:{cleaned_end_offset}|{chunk_text_sha256}"
        )
    else:
        canonical = (
            f"{document_id}|{page_id}|{configuration_id}|{configuration_sha256}|"
            f"{cleaned_start_offset}:{cleaned_end_offset}|{chunk_text_sha256}"
        )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    cfg_tag = re.sub(r"[^a-z0-9]+", "_", configuration_id.lower()).strip("_")
    return f"{page_id}__{cfg_tag}__{cleaned_start_offset:06d}_{cleaned_end_offset:06d}_{digest}"


def classify_evidence_mapping(
    span_mapping: dict[str, Any],
    cleaned_start_offset: int,
    cleaned_end_offset: int,
) -> tuple[int, int, str, str]:
    """Recover original ``[orig_start, orig_end)`` via ``recover_original_span`` and classify precision.

    Never duplicates offset arithmetic: uses ``app.preprocessing.text_preprocessor.recover_original_span``.
    """
    orig_start, orig_end = recover_original_span(span_mapping, cleaned_start_offset, cleaned_end_offset)

    touches_transformed = False
    encloses_deleted_span = False
    for o0, o1, c0, c1, op in span_mapping.get("segments", []):
        if c1 > c0:
            if max(cleaned_start_offset, c0) < min(cleaned_end_offset, c1) and op != "unchanged":
                touches_transformed = True
                break
        elif cleaned_start_offset < c0 < cleaned_end_offset:
            encloses_deleted_span = True
            break

    if touches_transformed or encloses_deleted_span:
        return (
            orig_start,
            orig_end,
            EVIDENCE_STATUS_CONSERVATIVE_COVERING,
            (
                "Recovered original range is a conservative bounding span covering transformed or "
                "removed upstream segments inside [cleaned_start_offset, cleaned_end_offset)."
            ),
        )

    if orig_start == cleaned_start_offset and orig_end == cleaned_end_offset:
        return (
            orig_start,
            orig_end,
            EVIDENCE_STATUS_EXACT_DIRECT,
            "All intersecting upstream segments are unchanged and aligned 1:1 with original extracted offsets.",
        )

    return (
        orig_start,
        orig_end,
        EVIDENCE_STATUS_EXACT_SHIFTED,
        (
            "Chunk characters map 1:1 to original extracted text, shifted in start/end offset by "
            "upstream edits earlier on the same physical page."
        ),
    )


def build_chunk_record(
    *,
    page_record: dict[str, Any],
    chunk_config: dict[str, Any],
    chunk_config_file_sha256: str,
    chunk_index_within_page: int,
    total_chunks_in_page: int,
    cleaned_start_offset: int,
    cleaned_end_offset: int,
    chunk_text: str,
    schema_version: str = CHUNKING_SCHEMA_VERSION,
    config_version: str = CHUNKING_CONFIG_VERSION,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a fully populated, evidence-linked chunk record from one preprocessed page slice."""
    cleaned_text = page_record["cleaned_text"]
    if chunk_text != cleaned_text[cleaned_start_offset:cleaned_end_offset]:
        raise ChunkingError(
            f"chunk_text slice mismatch on {page_record.get('page_id')} [{cleaned_start_offset}:{cleaned_end_offset})."
        )

    smap = page_record["span_mapping"]
    orig_s, orig_e, map_status, map_note = classify_evidence_mapping(
        smap, cleaned_start_offset, cleaned_end_offset
    )
    chunk_sha = sha256_text(chunk_text)
    cfg_id = chunk_config["configuration_id"]
    cfg_sha = chunk_config["configuration_sha256"]
    exec_fp: str | None = None
    if chunk_config.get("strategy") == STRATEGY_SEMANTIC:
        if not extra_fields or not isinstance(extra_fields.get("semantic_execution_fingerprint"), str):
            raise ChunkingError(
                "Semantic chunk records require 'semantic_execution_fingerprint' in extra_fields."
            )
        exec_fp = extra_fields["semantic_execution_fingerprint"]

    chunk_id = generate_chunk_id(
        document_id=page_record["document_id"],
        page_id=page_record["page_id"],
        configuration_id=cfg_id,
        configuration_sha256=cfg_sha,
        cleaned_start_offset=cleaned_start_offset,
        cleaned_end_offset=cleaned_end_offset,
        chunk_text_sha256=chunk_sha,
        execution_fingerprint=exec_fp,
    )
    inherited_warnings = list(page_record.get("quality_warnings", []))
    non_ws = sum(1 for ch in chunk_text if not ch.isspace())
    words = len(chunk_text.split())

    record: dict[str, Any] = {
        "chunk_id": chunk_id,
        "chunking_schema_version": schema_version,
        "chunking_config_version": config_version,
        "configuration_id": cfg_id,
        "configuration_sha256": cfg_sha,
        "chunking_config_file_sha256": chunk_config_file_sha256,
        "chunking_strategy": chunk_config["strategy"],
        "chunk_size": chunk_config["chunk_size"],
        "chunk_overlap": chunk_config["chunk_overlap"],
        "step_size": chunk_config["step_size"],
        "measurement_unit": chunk_config["measurement_unit"],
        "cross_page_chunking": chunk_config["cross_page_chunking"],
        "chunk_index_within_page": chunk_index_within_page,
        "total_chunks_in_page": total_chunks_in_page,
        "document_id": page_record["document_id"],
        "page_id": page_record["page_id"],
        "filename": page_record["filename"],
        "relative_path": page_record["relative_path"],
        "source_sha256": page_record["source_sha256"],
        "page_number": page_record["page_number"],
        "page_number_basis": page_record.get("page_number_basis", "1_based_physical_pdf_page_index"),
        "total_document_pages": page_record["total_document_pages"],
        "title": page_record.get("title"),
        "title_verification_status": page_record.get("title_verification_status"),
        "document_type": page_record.get("document_type"),
        "publication_identifier": page_record.get("publication_identifier"),
        "source_url": page_record.get("source_url"),
        "source_verification_status": page_record.get("source_verification_status"),
        "license_status": page_record.get("license_status"),
        "chunk_text": chunk_text,
        "chunk_text_sha256": chunk_sha,
        "cleaned_page_text_sha256": page_record["cleaned_text_sha256"],
        "original_page_text_sha256": page_record["original_text_sha256"],
        "cleaned_start_offset": cleaned_start_offset,
        "cleaned_end_offset": cleaned_end_offset,
        "offset_convention": "zero_based_half_open_unicode_code_point_offsets",
        "original_start_offset": orig_s,
        "original_end_offset": orig_e,
        "original_evidence_spans": [
            {
                "start_offset": orig_s,
                "end_offset": orig_e,
                "basis": "original_extracted_page_text",
                "offset_convention": "zero_based_half_open_unicode_code_point_offsets",
                "is_conservative_covering_range": map_status == EVIDENCE_STATUS_CONSERVATIVE_COVERING,
            }
        ],
        "evidence_mapping_status": map_status,
        "evidence_mapping_note": map_note,
        "character_count": len(chunk_text),
        "non_whitespace_character_count": non_ws,
        "word_count": words,
        "is_empty_or_whitespace": non_ws == 0,
        "preprocessing_status": page_record.get("preprocessing_status"),
        "quality_warnings": inherited_warnings,
        "has_inherited_quality_warnings": len(inherited_warnings) > 0,
    }
    if extra_fields:
        record.update(extra_fields)
    return record


def validate_chunk_record(
    record: Any,
    *,
    expected_config: dict[str, Any] | None = None,
    page_record: dict[str, Any] | None = None,
) -> list[str]:
    """Validate structural, offset, hash, capacity, and provenance invariants on one chunk record.

    Note on validation boundary:
    - When ``page_record`` is ``None``, validates per-record schema, capacity, overlap, and
      semantic identity/fingerprint consistency only; it cannot verify cleaned source slice
      equality or ``recover_original_span()`` accuracy without the source page.
    - When ``page_record`` is supplied, also enforces exact slice matching, page SHA-256
      consistency, inherited quality warnings, and recovered original evidence offsets.
    """
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["Chunk record must be a JSON object."]

    missing = sorted(REQUIRED_CHUNK_FIELDS - set(record.keys()))
    if missing:
        errors.append(f"Chunk record missing required field(s): {missing}.")
        return errors

    cid = record["chunk_id"]
    if not isinstance(cid, str) or not cid:
        errors.append("chunk_id must be a non-empty string.")
    if record["chunking_schema_version"] != CHUNKING_SCHEMA_VERSION:
        errors.append(f"Unsupported chunking_schema_version: {record['chunking_schema_version']!r}.")
    if not _is_non_bool_int(record["chunk_size"]) or not _is_non_bool_int(record["chunk_overlap"]):
        errors.append("chunk_size and chunk_overlap must be non-boolean integers.")
    elif record["chunk_size"] <= 0 or not (0 <= record["chunk_overlap"] < record["chunk_size"]):
        errors.append("Invalid chunk_overlap / chunk_size relationship in record.")
    elif record.get("chunking_strategy") in (STRATEGY_RECURSIVE, STRATEGY_SEMANTIC):
        if record["step_size"] is not None:
            errors.append(
                f"{record.get('chunking_strategy')} chunk record step_size must be None "
                "(variable boundary steps)."
            )
        ov_prev = record.get("actual_overlap_with_previous")
        if ov_prev is not None and (
            not _is_non_bool_int(ov_prev) or ov_prev < 0 or ov_prev > record["chunk_overlap"]
        ):
            errors.append(
                f"Invalid actual_overlap_with_previous={ov_prev!r} on chunk '{cid}'."
            )
    elif record["step_size"] != record["chunk_size"] - record["chunk_overlap"]:
        errors.append("step_size disagrees with chunk_size - chunk_overlap.")
    if record["cross_page_chunking"] is not False:
        errors.append("cross_page_chunking must be boolean false.")
    if record["measurement_unit"] != MEASUREMENT_UNIT_CODEPOINTS:
        errors.append("measurement_unit must be unicode_codepoints.")

    c_idx = record["chunk_index_within_page"]
    c_tot = record["total_chunks_in_page"]
    if not _is_non_bool_int(c_idx) or not _is_non_bool_int(c_tot) or c_idx < 0 or c_tot <= 0 or c_idx >= c_tot:
        errors.append(f"Invalid page chunk indexing: index={c_idx!r}, total={c_tot!r}.")
    elif c_idx == 0 and record.get("chunking_strategy") in (STRATEGY_RECURSIVE, STRATEGY_SEMANTIC):
        if record.get("actual_overlap_with_previous", 0) != 0:
            errors.append(
                f"First emitted chunk (index 0) must have actual_overlap_with_previous=0, "
                f"got {record.get('actual_overlap_with_previous')!r}."
            )

    cs = record["cleaned_start_offset"]
    ce = record["cleaned_end_offset"]
    os_ = record["original_start_offset"]
    oe_ = record["original_end_offset"]
    char_cnt = record["character_count"]
    if not all(
        _is_non_bool_int(x)
        for x in (cs, ce, os_, oe_, char_cnt, record["page_number"], record["total_document_pages"])
    ):
        errors.append("Offset, character_count, and page numbers must be non-boolean integers.")
    else:
        if cs < 0 or ce <= cs:
            errors.append(f"Invalid cleaned offsets [{cs}, {ce}).")
        if os_ < 0 or oe_ < os_:
            errors.append(f"Invalid original offsets [{os_}, {oe_}).")
        if (ce - cs) != char_cnt:
            errors.append("character_count does not equal cleaned_end_offset - cleaned_start_offset.")
        if _is_non_bool_int(record["chunk_size"]) and char_cnt > record["chunk_size"]:
            errors.append(
                f"character_count ({char_cnt}) exceeds configured chunk_size ({record['chunk_size']})."
            )

    ctext = record["chunk_text"]
    if not isinstance(ctext, str):
        errors.append("chunk_text must be a string.")
    else:
        if _is_non_bool_int(char_cnt) and len(ctext) != char_cnt:
            errors.append("len(chunk_text) does not equal character_count.")
        if sha256_text(ctext) != record["chunk_text_sha256"]:
            errors.append(f"chunk_text_sha256 mismatch on '{cid}'.")

    if record["evidence_mapping_status"] not in VALID_EVIDENCE_STATUSES:
        errors.append(f"Invalid evidence_mapping_status: {record['evidence_mapping_status']!r}.")
    spans = record["original_evidence_spans"]
    if not isinstance(spans, list) or not spans or spans[0].get("start_offset") != os_ or spans[0].get("end_offset") != oe_:
        errors.append("original_evidence_spans does not match original_start_offset/original_end_offset.")

    exec_fp_for_id: str | None = None
    if record.get("chunking_strategy") == STRATEGY_SEMANTIC:
        sem_missing = sorted(SEMANTIC_REQUIRED_RECORD_FIELDS - set(record.keys()))
        if sem_missing:
            errors.append(f"Semantic chunk record missing required provenance field(s): {sem_missing}.")
        else:
            alg_sha = record["algorithm_configuration_sha256"]
            cfg_sha = record["configuration_sha256"]
            prov_fp = record["embedding_provider_fingerprint"]
            exec_fp = record["semantic_execution_fingerprint"]
            if not isinstance(cfg_sha, str) or not _SHA256_HEX_RE.fullmatch(cfg_sha):
                errors.append("Invalid semantic configuration_sha256 format.")
            if not isinstance(alg_sha, str) or not _SHA256_HEX_RE.fullmatch(alg_sha) or alg_sha != cfg_sha:
                errors.append("Semantic algorithm_configuration_sha256 missing, malformed, or disagrees with configuration_sha256.")
            for fld in ("embedding_provider_id", "embedding_model_id", "embedding_model_revision", "semantic_boundary_reason"):
                val = record[fld]
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"Semantic field '{fld}' must be a non-empty string.")
            emb_dim = record["embedding_dimension"]
            if not _is_non_bool_int(emb_dim) or emb_dim <= 0:
                errors.append(f"embedding_dimension must be a positive integer, got {emb_dim!r}.")
            if not isinstance(prov_fp, str) or not _SHA256_HEX_RE.fullmatch(prov_fp):
                errors.append("Invalid embedding_provider_fingerprint (expected 64-char hex SHA-256).")
            if not isinstance(exec_fp, str) or not _SHA256_HEX_RE.fullmatch(exec_fp):
                errors.append("Invalid semantic_execution_fingerprint (expected 64-char hex SHA-256).")
            elif (
                isinstance(cfg_sha, str)
                and _SHA256_HEX_RE.fullmatch(cfg_sha)
                and isinstance(prov_fp, str)
                and _SHA256_HEX_RE.fullmatch(prov_fp)
            ):
                expected_exec_fp = compute_semantic_execution_fingerprint(cfg_sha, prov_fp)
                if exec_fp != expected_exec_fp:
                    errors.append("semantic_execution_fingerprint disagrees with algorithm and provider fingerprints.")
                else:
                    exec_fp_for_id = exec_fp
            is_mock = record["is_mock_embedding"]
            p_status = record["embedding_provider_status"]
            if not isinstance(is_mock, bool):
                errors.append("is_mock_embedding must be a boolean.")
            elif p_status not in SEMANTIC_VALID_EXECUTION_STATUSES or p_status == "NOT_CONFIGURED":
                errors.append(f"Invalid emitted semantic embedding_provider_status: {p_status!r}.")
            elif is_mock and p_status != "MOCK_ONLY":
                errors.append("is_mock_embedding=True requires embedding_provider_status='MOCK_ONLY'.")
            elif not is_mock and p_status == "MOCK_ONLY":
                errors.append("is_mock_embedding=False cannot use embedding_provider_status='MOCK_ONLY'.")
            if c_idx == 0 and isinstance(record["semantic_boundary_reason"], str):
                if record["semantic_boundary_reason"].startswith("semantic_boundary_detected:"):
                    errors.append("First chunk (index 0) cannot claim semantic_boundary_detected from a previous chunk.")

    expected_id = generate_chunk_id(
        document_id=record["document_id"],
        page_id=record["page_id"],
        configuration_id=record["configuration_id"],
        configuration_sha256=record["configuration_sha256"],
        cleaned_start_offset=cs,
        cleaned_end_offset=ce,
        chunk_text_sha256=record["chunk_text_sha256"],
        execution_fingerprint=exec_fp_for_id,
    )
    if cid != expected_id:
        errors.append(f"Non-deterministic or invalid chunk_id '{cid}' (expected '{expected_id}').")

    if expected_config is not None:
        if record["configuration_id"] != expected_config["configuration_id"]:
            errors.append("Chunk configuration_id does not match requested configuration.")
        if record["configuration_sha256"] != expected_config["configuration_sha256"]:
            errors.append("Chunk configuration_sha256 does not match requested configuration.")

    if page_record is not None:
        ptext = page_record["cleaned_text"]
        if ce > len(ptext) or ctext != ptext[cs:ce]:
            errors.append(f"chunk_text does not match page cleaned_text[{cs}:{ce}] on '{cid}'.")
        if record["document_id"] != page_record["document_id"] or record["page_id"] != page_record["page_id"]:
            errors.append(f"Chunk document/page identity mismatch on '{cid}'.")
        if record["page_number"] != page_record["page_number"]:
            errors.append(f"Chunk page_number mismatch on '{cid}'.")
        if record["source_sha256"] != page_record["source_sha256"]:
            errors.append(f"Chunk source_sha256 mismatch on '{cid}'.")
        if record["cleaned_page_text_sha256"] != page_record["cleaned_text_sha256"]:
            errors.append(f"Chunk cleaned_page_text_sha256 mismatch on '{cid}'.")
        if record["original_page_text_sha256"] != page_record["original_text_sha256"]:
            errors.append(f"Chunk original_page_text_sha256 mismatch on '{cid}'.")
        if list(record["quality_warnings"]) != list(page_record.get("quality_warnings", [])):
            errors.append(f"Chunk quality_warnings do not match inherited page warnings on '{cid}'.")
        rec_o0, rec_o1 = recover_original_span(page_record["span_mapping"], cs, ce)
        if os_ != rec_o0 or oe_ != rec_o1:
            errors.append(
                f"Recovered original span [{os_}, {oe_}) disagrees with recover_original_span() [{rec_o0}, {rec_o1}) on '{cid}'."
            )

    return errors
