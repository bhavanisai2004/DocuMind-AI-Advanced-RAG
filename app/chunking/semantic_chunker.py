"""Provider-independent semantic chunking algorithm using adjacent sentence cosine similarity (M03-C / M03-C-FIX-01).

This module implements the hardened 11-step semantic chunking workflow:
  1. Segment a cleaned page into contiguous Unicode code-point sentence intervals.
  2. Apply recursive fallback to split any oversized interval above ``maximum_chunk_size``.
  3. Coalesce or preserve whitespace-only intervals for 100% source coverage without ever
     sending whitespace-only inputs to an embedding provider.
  4. Request embeddings strictly for non-whitespace content units via ``EmbeddingProvider``.
  5. Validate all returned vectors against the shared normal-range IEEE-754 numerical contract.
  6. Compute scale-stable adjacent-unit cosine similarities.
  7. Detect candidate semantic boundaries (``similarity < threshold``).
  8. Group consecutive units into chunks honoring hard maximum, preferred minimum, and overlap.
  9. Emit provenance-complete chunk records whose ``chunk_id`` binds BOTH algorithm config
     fingerprint AND embedding provider/model fingerprint via ``semantic_execution_fingerprint``.

IMPORTANT SAFETY CONSTRAINTS
-----------------------------
- Real corpus artifact publication is BLOCKED when ``embedding_provider_status == "NOT_CONFIGURED"``
  or when the provider is flagged ``is_mock=True`` (``MOCK_ONLY``).
- Mock provider is permitted ONLY for in-memory synthetic tests and synthetic demonstrations.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from app.chunking.chunk_contracts import (
    CHUNKING_SCHEMA_VERSION,
    MEASUREMENT_UNIT_CODEPOINTS,
    OVERLAP_POLICY_COMPLETE_UNITS,
    SEMANTIC_ALGORITHM_IMPLEMENTATION_VERSION,
    SEMANTIC_IDENTITY_SCHEMA_VERSION,
    STRATEGY_SEMANTIC,
    _SAFE_ID_RE,
    ChunkingConfigError,
    ChunkingError,
    build_chunk_record,
    compute_semantic_execution_fingerprint,
)
from app.chunking.fixed_size_chunker import chunk_text_window_ranges
from app.chunking.recursive_chunker import recursive_split_interval
from app.chunking.semantic_similarity import (
    SemanticSimilarityError,
    adjacent_cosine_similarities,
    validate_vector,
)
from app.chunking.sentence_segmenter import (
    segment_into_sentence_intervals,
    validate_intervals_cover_text,
)
from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
    EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED,
    VALID_PROVIDER_STATUSES,
    EmbeddingProvider,
    EmbeddingProviderMetadata,
    EmbeddingValidationError,
    embed_texts_validated,
)

DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH = Path("configs") / "semantic_chunking_config_v2.json"
HISTORICAL_SEMANTIC_CHUNKING_CONFIG_PATH = Path("configs") / "semantic_chunking_config.json"

SUPPORTED_SEMANTIC_SCHEMA_VERSIONS = frozenset({"1.0.0", "2.0.0"})
DEFAULT_SENTENCE_SEGMENTATION_POLICY = "deterministic_regex_v1"
DEFAULT_OVERSIZED_FALLBACK_POLICY = "recursive_min_level_sentence_boundary_v1"
DEFAULT_WHITESPACE_HANDLING_POLICY = "attach_or_preserve_100pct_coverage_v1"

_VALID_BOUNDARY_RULES = frozenset({"split_when_similarity_below_threshold"})
_VALID_SIMILARITY_METRICS = frozenset({"cosine_similarity"})
_VALID_OVERLAP_POLICIES = frozenset({OVERLAP_POLICY_COMPLETE_UNITS})


class SemanticChunkingError(ChunkingError):
    """Raised for semantic chunking algorithm failures."""


class SemanticConfigError(ChunkingConfigError):
    """Raised when semantic chunking configuration is invalid."""


class SemanticProviderGuardError(SemanticChunkingError):
    """Raised when a mock or unconfigured provider attempts to publish real corpus artifacts."""


def _is_non_bool_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int)


def _is_positive_non_bool_int(val: Any) -> bool:
    return _is_non_bool_int(val) and val > 0


def validate_semantic_configuration(raw_cfg: Any) -> dict[str, Any]:
    """Validate and normalize one semantic chunking configuration entry strictly (M03-C-FIX-01)."""
    if not isinstance(raw_cfg, dict):
        raise SemanticConfigError("Semantic configuration entry must be a JSON object.")

    required = {
        "configuration_id",
        "strategy",
        "maximum_chunk_size",
        "preferred_minimum_chunk_size",
        "maximum_overlap",
        "overlap_policy",
        "measurement_unit",
        "cross_page_chunking",
        "similarity_metric",
        "initial_similarity_threshold",
        "boundary_rule",
        "embedding_provider_status",
    }
    missing = sorted(required - set(raw_cfg.keys()))
    if missing:
        raise SemanticConfigError(
            f"Semantic configuration missing required key(s): {missing}."
        )

    config_id = raw_cfg["configuration_id"]
    if not isinstance(config_id, str) or not _SAFE_ID_RE.fullmatch(config_id):
        raise SemanticConfigError(
            f"Invalid configuration_id {config_id!r}; expected safe alphanumeric/underscore ID."
        )

    schema_ver = raw_cfg.get("schema_version", CHUNKING_SCHEMA_VERSION)
    if not isinstance(schema_ver, str) or schema_ver not in SUPPORTED_SEMANTIC_SCHEMA_VERSIONS:
        raise SemanticConfigError(
            f"Unsupported semantic schema_version {schema_ver!r}; supported: {sorted(SUPPORTED_SEMANTIC_SCHEMA_VERSIONS)}."
        )

    strategy = raw_cfg["strategy"]
    if strategy != STRATEGY_SEMANTIC:
        raise SemanticConfigError(
            f"validate_semantic_configuration only handles 'semantic', got {strategy!r}."
        )

    max_size = raw_cfg["maximum_chunk_size"]
    pref_min = raw_cfg["preferred_minimum_chunk_size"]
    max_overlap = raw_cfg["maximum_overlap"]
    if not _is_positive_non_bool_int(max_size):
        raise SemanticConfigError(f"maximum_chunk_size must be a positive integer, got {max_size!r}.")
    if not _is_positive_non_bool_int(pref_min):
        raise SemanticConfigError(f"preferred_minimum_chunk_size must be a positive integer, got {pref_min!r}.")
    if not _is_non_bool_int(max_overlap) or max_overlap < 0:
        raise SemanticConfigError(f"maximum_overlap must be a non-negative integer, got {max_overlap!r}.")
    if max_overlap >= max_size:
        raise SemanticConfigError(
            f"maximum_overlap ({max_overlap}) must be < maximum_chunk_size ({max_size})."
        )
    if pref_min > max_size:
        raise SemanticConfigError(
            f"preferred_minimum_chunk_size ({pref_min}) must be <= maximum_chunk_size ({max_size})."
        )

    overlap_policy = raw_cfg["overlap_policy"]
    if overlap_policy not in _VALID_OVERLAP_POLICIES:
        raise SemanticConfigError(
            f"overlap_policy must be one of {sorted(_VALID_OVERLAP_POLICIES)}, got {overlap_policy!r}."
        )

    unit = raw_cfg["measurement_unit"]
    if unit != MEASUREMENT_UNIT_CODEPOINTS:
        raise SemanticConfigError(
            f"measurement_unit must be '{MEASUREMENT_UNIT_CODEPOINTS}', got {unit!r}."
        )
    cross_page = raw_cfg["cross_page_chunking"]
    if not isinstance(cross_page, bool) or cross_page is not False:
        raise SemanticConfigError("cross_page_chunking must be boolean false.")

    sim_metric = raw_cfg["similarity_metric"]
    if sim_metric not in _VALID_SIMILARITY_METRICS:
        raise SemanticConfigError(
            f"similarity_metric must be one of {sorted(_VALID_SIMILARITY_METRICS)}, got {sim_metric!r}."
        )

    threshold = raw_cfg["initial_similarity_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise SemanticConfigError(
            f"initial_similarity_threshold must be a finite number in [-1.0, 1.0], got {threshold!r}."
        )
    try:
        threshold_f = float(threshold)
    except OverflowError as exc:
        raise SemanticConfigError("initial_similarity_threshold overflowed float conversion.") from exc
    if not math.isfinite(threshold_f) or not (-1.0 <= threshold_f <= 1.0):
        raise SemanticConfigError(
            f"initial_similarity_threshold must be finite in [-1.0, 1.0], got {threshold!r}."
        )

    boundary_rule = raw_cfg["boundary_rule"]
    if boundary_rule not in _VALID_BOUNDARY_RULES:
        raise SemanticConfigError(
            f"boundary_rule must be one of {sorted(_VALID_BOUNDARY_RULES)}, got {boundary_rule!r}."
        )

    provider_status = raw_cfg["embedding_provider_status"]
    if not isinstance(provider_status, str) or provider_status not in VALID_PROVIDER_STATUSES:
        raise SemanticConfigError(
            f"embedding_provider_status must be one of {sorted(VALID_PROVIDER_STATUSES)}, got {provider_status!r}."
        )

    alg_ver = raw_cfg.get("algorithm_implementation_version", SEMANTIC_ALGORITHM_IMPLEMENTATION_VERSION)
    id_ver = raw_cfg.get("identity_schema_version", SEMANTIC_IDENTITY_SCHEMA_VERSION)
    seg_pol = raw_cfg.get("sentence_segmentation_policy", DEFAULT_SENTENCE_SEGMENTATION_POLICY)
    fb_pol = raw_cfg.get("oversized_unit_fallback_policy", DEFAULT_OVERSIZED_FALLBACK_POLICY)
    ws_pol = raw_cfg.get("whitespace_handling_policy", DEFAULT_WHITESPACE_HANDLING_POLICY)
    for lbl, s_val in (
        ("algorithm_implementation_version", alg_ver),
        ("identity_schema_version", id_ver),
        ("sentence_segmentation_policy", seg_pol),
        ("oversized_unit_fallback_policy", fb_pol),
        ("whitespace_handling_policy", ws_pol),
    ):
        if not isinstance(s_val, str) or not s_val.strip():
            raise SemanticConfigError(f"{lbl} must be a non-empty string, got {s_val!r}.")

    validated = dict(raw_cfg)
    validated["schema_version"] = schema_ver
    validated["algorithm_implementation_version"] = alg_ver
    validated["identity_schema_version"] = id_ver
    validated["sentence_segmentation_policy"] = seg_pol
    validated["oversized_unit_fallback_policy"] = fb_pol
    validated["whitespace_handling_policy"] = ws_pol
    validated["initial_similarity_threshold"] = threshold_f
    validated["chunk_size"] = max_size
    validated["chunk_overlap"] = max_overlap
    validated["step_size"] = None
    alg_sha = _compute_semantic_config_sha256(validated)
    validated["configuration_sha256"] = alg_sha
    validated["algorithm_configuration_sha256"] = alg_sha
    return validated


def _compute_semantic_config_sha256(cfg: dict[str, Any]) -> str:
    """Compute canonical SHA-256 algorithm configuration fingerprint over all behavior fields."""
    canonical = {
        "chunking_schema_version": cfg.get("schema_version", CHUNKING_SCHEMA_VERSION),
        "algorithm_implementation_version": cfg.get(
            "algorithm_implementation_version", SEMANTIC_ALGORITHM_IMPLEMENTATION_VERSION
        ),
        "identity_schema_version": cfg.get(
            "identity_schema_version", SEMANTIC_IDENTITY_SCHEMA_VERSION
        ),
        "configuration_id": cfg["configuration_id"],
        "strategy": cfg["strategy"],
        "maximum_chunk_size": cfg["maximum_chunk_size"],
        "preferred_minimum_chunk_size": cfg["preferred_minimum_chunk_size"],
        "maximum_overlap": cfg["maximum_overlap"],
        "overlap_policy": cfg.get("overlap_policy", OVERLAP_POLICY_COMPLETE_UNITS),
        "similarity_metric": cfg["similarity_metric"],
        "initial_similarity_threshold": cfg["initial_similarity_threshold"],
        "boundary_rule": cfg["boundary_rule"],
        "measurement_unit": cfg["measurement_unit"],
        "cross_page_chunking": cfg["cross_page_chunking"],
        "sentence_segmentation_policy": cfg.get(
            "sentence_segmentation_policy", DEFAULT_SENTENCE_SEGMENTATION_POLICY
        ),
        "oversized_unit_fallback_policy": cfg.get(
            "oversized_unit_fallback_policy", DEFAULT_OVERSIZED_FALLBACK_POLICY
        ),
        "whitespace_handling_policy": cfg.get(
            "whitespace_handling_policy", DEFAULT_WHITESPACE_HANDLING_POLICY
        ),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_semantic_chunking_config(
    config_path: Path = DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH,
) -> tuple[dict[str, Any], str]:
    """Load and validate a semantic chunking JSON config file (defaults to V2)."""
    config_path = Path(config_path)
    if not config_path.exists() or not config_path.is_file():
        raise SemanticConfigError(f"Semantic chunking config not found: {config_path}")
    raw_bytes = config_path.read_bytes()
    cfg_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SemanticConfigError(f"Unable to parse semantic chunking config: {exc}") from exc

    if not isinstance(data, dict):
        raise SemanticConfigError("Semantic chunking config root must be a JSON object.")
    configs_raw = data.get("configurations")
    if not isinstance(configs_raw, list) or not configs_raw:
        raise SemanticConfigError("Semantic chunking config must have a non-empty 'configurations' list.")

    for entry in configs_raw:
        if isinstance(entry, dict) and entry.get("strategy") == STRATEGY_SEMANTIC:
            return validate_semantic_configuration(entry), cfg_sha

    raise SemanticConfigError(
        "No semantic strategy configuration found in semantic chunking config."
    )


def guard_real_corpus_semantic_execution(
    provider: EmbeddingProvider | None,
    *,
    config: dict[str, Any],
    allow_mock_for_synthetic_test: bool = False,
) -> None:
    """Fail-closed gate blocking unconfigured or mock providers from real corpus execution."""
    provider_status = config.get("embedding_provider_status", EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED)

    if provider is None:
        raise SemanticProviderGuardError(
            "Real corpus semantic chunking is BLOCKED: no embedding provider supplied."
        )

    meta = provider.metadata
    if not allow_mock_for_synthetic_test:
        if provider_status == EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED:
            raise SemanticProviderGuardError(
                "Real corpus semantic chunking is BLOCKED: embedding_provider_status is NOT_CONFIGURED. "
                "Configure a real embedding provider in M04 before proceeding."
            )
        if meta.is_mock or meta.provider_status == EMBEDDING_PROVIDER_STATUS_MOCK_ONLY:
            raise SemanticProviderGuardError(
                f"Real corpus semantic chunking is BLOCKED: provider '{meta.provider_id}' is MOCK_ONLY. "
                "Mock embeddings must never be used to publish approved real-corpus semantic artifacts."
            )
        if provider_status == EMBEDDING_PROVIDER_STATUS_MOCK_ONLY:
            raise SemanticProviderGuardError(
                "Real corpus semantic chunking is BLOCKED: config declares embedding_provider_status=MOCK_ONLY."
            )
    elif not meta.is_mock:
        raise SemanticProviderGuardError(
            f"allow_mock_for_synthetic_test=True is reserved for synthetic mock tests; got '{meta.provider_id}'."
        )


def _segment_and_cap_page(
    cleaned_text: str,
    *,
    max_size: int,
) -> list[tuple[int, int]]:
    """Segment text into sentence intervals; apply recursive fallback for oversized units."""
    raw_intervals = segment_into_sentence_intervals(cleaned_text, max_sentence_length=None)
    if not raw_intervals:
        return []

    result: list[tuple[int, int]] = []
    for start, end in raw_intervals:
        if end - start <= max_size:
            result.append((start, end))
        else:
            sub_units = recursive_split_interval(
                cleaned_text,
                start,
                end,
                chunk_size=max_size,
                min_level_idx=2,
            )
            for sub_start, sub_end, _boundary_label in sub_units:
                if sub_end > sub_start:
                    result.append((sub_start, sub_end))
    return result


def _coalesce_whitespace_intervals(
    text: str,
    intervals: list[tuple[int, int]],
    *,
    max_size: int,
) -> list[tuple[int, int, bool]]:
    """Attach whitespace-only intervals to adjacent units within ``max_size``, preserving 100% coverage.

    Returns list of ``(start, end, is_content)`` where whitespace-only intervals that exceed
    merge capacity remain explicitly flagged ``is_content=False`` and are never sent for embedding.
    """
    if not intervals:
        return []

    # Pass 1: Attach trailing/interior whitespace backward when fitting inside max_size.
    merged_backward: list[tuple[int, int]] = []
    for s, e in intervals:
        is_ws = not text[s:e].strip()
        if is_ws and merged_backward and (e - merged_backward[-1][0]) <= max_size:
            merged_backward[-1] = (merged_backward[-1][0], e)
        else:
            merged_backward.append((s, e))

    # Pass 2: Attach leading/remaining whitespace forward to the following interval when fitting.
    final: list[tuple[int, int]] = []
    idx = 0
    m = len(merged_backward)
    while idx < m:
        s, e = merged_backward[idx]
        if not text[s:e].strip() and idx + 1 < m:
            next_s, next_e = merged_backward[idx + 1]
            if (next_e - s) <= max_size:
                merged_backward[idx + 1] = (s, next_e)
                idx += 1
                continue
        final.append((s, e))
        idx += 1

    return [(s, e, bool(text[s:e].strip())) for s, e in final]


def _group_and_overlap_units(
    units: list[tuple[int, int, bool]],
    gap_similarities: list[float | None],
    gap_boundaries: list[bool],
    *,
    max_size: int,
    pref_min: int,
    max_overlap: int,
) -> list[tuple[list[int], list[int]]]:
    """Group intervals into chunks with complete-unit overlap strictly bounded by ``max_size``.

    - Standalone whitespace-only units (``is_content=False``) are never discarded, never trigger
      semantic breaks on their own, and are not carried backward as content overlap.
    - Every emitted group starts contiguously covering ``[0, len(text))`` without gaps.
    """
    n = len(units)
    if n == 0:
        return []

    chunks: list[tuple[list[int], list[int]]] = []
    next_own_start = 0
    prev_own_indices: list[int] = []

    while next_own_start < n:
        first_s, first_e, first_is_content = units[next_own_start]
        first_own_len = first_e - first_s

        overlap_indices: list[int] = []
        overlap_len = 0
        # Carry complete preceding content units as overlap only into content-starting chunks.
        if first_is_content and prev_own_indices and max_overlap > 0:
            for prev_i in reversed(prev_own_indices):
                ps, pe, prev_is_content = units[prev_i]
                if not prev_is_content:
                    break
                u_len = pe - ps
                if overlap_len + u_len > max_overlap:
                    break
                if overlap_len + u_len + first_own_len > max_size:
                    break
                overlap_indices.insert(0, prev_i)
                overlap_len += u_len

        own_indices: list[int] = [next_own_start]
        own_len = first_own_len
        total_len = overlap_len + own_len
        own_has_content = first_is_content

        cursor = next_own_start + 1
        while cursor < n:
            cs, ce, is_content = units[cursor]
            u_len = ce - cs
            if total_len + u_len > max_size:
                break
            gap_idx = cursor - 1
            if (
                own_has_content
                and gap_idx < len(gap_boundaries)
                and gap_boundaries[gap_idx]
                and own_len >= pref_min
            ):
                break
            own_indices.append(cursor)
            own_len += u_len
            total_len += u_len
            if is_content:
                own_has_content = True
            cursor += 1

        chunks.append((overlap_indices, own_indices))
        prev_own_indices = own_indices
        next_own_start = cursor

    return chunks


def _semantic_extra_base(
    cfg: dict[str, Any],
    provider_meta: EmbeddingProviderMetadata,
    exec_fp: str,
) -> dict[str, Any]:
    """Build shared semantic provenance fields attached to every semantic chunk record."""
    return {
        "chunking_strategy": STRATEGY_SEMANTIC,
        "algorithm_implementation_version": cfg.get(
            "algorithm_implementation_version", SEMANTIC_ALGORITHM_IMPLEMENTATION_VERSION
        ),
        "identity_schema_version": cfg.get(
            "identity_schema_version", SEMANTIC_IDENTITY_SCHEMA_VERSION
        ),
        "algorithm_configuration_sha256": cfg["configuration_sha256"],
        "embedding_provider_id": provider_meta.provider_id,
        "embedding_model_id": provider_meta.model_id,
        "embedding_model_revision": provider_meta.model_revision,
        "embedding_dimension": provider_meta.embedding_dimension,
        "embedding_provider_fingerprint": provider_meta.compute_provider_fingerprint(),
        "semantic_execution_fingerprint": exec_fp,
        "is_mock_embedding": provider_meta.is_mock,
        "embedding_provider_status": provider_meta.provider_status,
        "similarity_metric": cfg.get("similarity_metric", "cosine_similarity"),
        "initial_similarity_threshold": cfg["initial_similarity_threshold"],
    }


def _build_whitespace_only_page_chunks(
    cleaned_text: str,
    page_record: dict[str, Any],
    cfg: dict[str, Any],
    cfg_file_sha: str,
    provider_meta: EmbeddingProviderMetadata,
    exec_fp: str,
) -> list[dict[str, Any]]:
    """Preserve non-empty whitespace-only pages at 100% coverage without calling embedding provider."""
    max_size = int(cfg["maximum_chunk_size"])
    ranges = chunk_text_window_ranges(len(cleaned_text), chunk_size=max_size, chunk_overlap=0)
    chunk_cfg = {
        **cfg,
        "chunk_size": max_size,
        "chunk_overlap": int(cfg["maximum_overlap"]),
        "step_size": None,
    }
    base_extra = _semantic_extra_base(cfg, provider_meta, exec_fp)
    total = len(ranges)
    records: list[dict[str, Any]] = []
    for idx, (cs, ce) in enumerate(ranges):
        reason = (
            "whitespace_only_page_preserved_without_embedding"
            if idx == 0
            else f"hard_size_limit_enforced_whitespace_only_page: maximum_chunk_size={max_size} reached"
        )
        extra = {
            **base_extra,
            "semantic_boundary_reason": reason,
            "actual_overlap_with_previous": 0,
            "sentence_unit_count": 1,
            "own_sentence_unit_count": 1,
        }
        records.append(
            build_chunk_record(
                page_record=page_record,
                chunk_config=chunk_cfg,
                chunk_config_file_sha256=cfg_file_sha,
                chunk_index_within_page=idx,
                total_chunks_in_page=total,
                cleaned_start_offset=cs,
                cleaned_end_offset=ce,
                chunk_text=cleaned_text[cs:ce],
                extra_fields=extra,
            )
        )
    return records


def _build_semantic_chunk_records(
    text: str,
    page_record: dict[str, Any],
    grouped_chunks: list[tuple[list[int], list[int]]],
    units: list[tuple[int, int, bool]],
    gap_similarities: list[float | None],
    gap_boundaries: list[bool],
    cfg: dict[str, Any],
    cfg_file_sha: str,
    provider_meta: EmbeddingProviderMetadata,
    exec_fp: str,
) -> list[dict[str, Any]]:
    """Build fully provenance-complete semantic chunk records preserving 100% of units."""
    chunk_cfg = dict(cfg)
    chunk_cfg.setdefault("chunk_size", cfg.get("maximum_chunk_size", cfg.get("chunk_size")))
    chunk_cfg.setdefault("chunk_overlap", cfg.get("maximum_overlap", cfg.get("chunk_overlap")))
    chunk_cfg.setdefault("step_size", None)

    base_extra = _semantic_extra_base(cfg, provider_meta, exec_fp)
    total_valid = len(grouped_chunks)
    records: list[dict[str, Any]] = []

    for chunk_idx, (overlap_indices, own_indices) in enumerate(grouped_chunks):
        all_indices = overlap_indices + own_indices
        chunk_start = units[all_indices[0]][0]
        chunk_end = units[all_indices[-1]][1]
        chunk_text = text[chunk_start:chunk_end]
        actual_overlap = sum(units[idx][1] - units[idx][0] for idx in overlap_indices)

        if chunk_idx == 0:
            boundary_reason = "first_chunk_no_preceding_boundary"
        else:
            prev_unit_idx = own_indices[0] - 1
            sim = gap_similarities[prev_unit_idx] if prev_unit_idx < len(gap_similarities) else None
            is_boundary = gap_boundaries[prev_unit_idx] if prev_unit_idx < len(gap_boundaries) else False
            if is_boundary and sim is not None:
                boundary_reason = (
                    f"semantic_boundary_detected: similarity={sim:.4f} < "
                    f"threshold={cfg['initial_similarity_threshold']:.4f}"
                )
            elif sim is not None:
                boundary_reason = (
                    f"hard_size_limit_enforced: similarity={sim:.4f} >= "
                    f"threshold={cfg['initial_similarity_threshold']:.4f} but "
                    f"maximum_chunk_size={cfg['maximum_chunk_size']} reached"
                )
            elif not units[prev_unit_idx][2] or not units[own_indices[0]][2]:
                boundary_reason = (
                    f"whitespace_preservation_boundary: maximum_chunk_size={cfg['maximum_chunk_size']} respected"
                )
            else:
                boundary_reason = "character_fallback_boundary"

        extra = {
            **base_extra,
            "semantic_boundary_reason": boundary_reason,
            "actual_overlap_with_previous": actual_overlap,
            "sentence_unit_count": len(all_indices),
            "own_sentence_unit_count": len(own_indices),
        }

        records.append(
            build_chunk_record(
                page_record=page_record,
                chunk_config=chunk_cfg,
                chunk_config_file_sha256=cfg_file_sha,
                chunk_index_within_page=chunk_idx,
                total_chunks_in_page=total_valid,
                cleaned_start_offset=chunk_start,
                cleaned_end_offset=chunk_end,
                chunk_text=chunk_text,
                extra_fields=extra,
            )
        )

    return records


def chunk_page_semantically(
    page_record: dict[str, Any],
    provider: EmbeddingProvider,
    cfg: dict[str, Any],
    cfg_file_sha: str,
    *,
    allow_mock_for_synthetic_test: bool = False,
) -> list[dict[str, Any]]:
    """Chunk one preprocessed page using the hardened 11-step semantic algorithm."""
    guard_real_corpus_semantic_execution(
        provider,
        config=cfg,
        allow_mock_for_synthetic_test=allow_mock_for_synthetic_test,
    )

    cleaned_text: str = page_record.get("cleaned_text", "")
    if cleaned_text == "":
        return []

    alg_sha = cfg["configuration_sha256"]
    provider_fp = provider.metadata.compute_provider_fingerprint()
    exec_fp = compute_semantic_execution_fingerprint(alg_sha, provider_fp)

    # Whitespace-only non-empty pages preserve 100% source coverage without calling embeddings.
    if not cleaned_text.strip():
        return _build_whitespace_only_page_chunks(
            cleaned_text,
            page_record,
            cfg,
            cfg_file_sha,
            provider.metadata,
            exec_fp,
        )

    max_size = int(cfg["maximum_chunk_size"])
    pref_min = int(cfg["preferred_minimum_chunk_size"])
    max_overlap = int(cfg["maximum_overlap"])
    threshold = float(cfg["initial_similarity_threshold"])

    raw_intervals = _segment_and_cap_page(cleaned_text, max_size=max_size)
    if not raw_intervals:
        return []

    units = _coalesce_whitespace_intervals(cleaned_text, raw_intervals, max_size=max_size)
    coverage_errors = validate_intervals_cover_text(cleaned_text, [(s, e) for s, e, _ in units])
    if coverage_errors:
        raise SemanticChunkingError(
            f"Interval coverage failure on page '{page_record.get('page_id')}': "
            + "; ".join(coverage_errors)
        )

    content_indices = [idx for idx, (_s, _e, is_c) in enumerate(units) if is_c]
    gap_similarities: list[float | None] = [None] * max(0, len(units) - 1)
    gap_boundaries: list[bool] = [False] * max(0, len(units) - 1)

    if len(content_indices) >= 2:
        content_texts = [cleaned_text[units[idx][0] : units[idx][1]] for idx in content_indices]
        try:
            response = embed_texts_validated(provider, content_texts)
        except EmbeddingValidationError as exc:
            raise SemanticChunkingError(
                f"Embedding validation failed for page '{page_record.get('page_id')}': {exc}"
            ) from exc

        vectors = list(response.vectors)
        for i, vec in enumerate(vectors):
            try:
                validate_vector(vec, name=f"embedding[{i}]")
            except SemanticSimilarityError as exc:
                raise SemanticChunkingError(
                    f"Invalid embedding vector at index {i} for page '{page_record.get('page_id')}': {exc}"
                ) from exc

        try:
            content_sims = adjacent_cosine_similarities(vectors)
        except SemanticSimilarityError as exc:
            raise SemanticChunkingError(
                f"Similarity computation failed for page '{page_record.get('page_id')}': {exc}"
            ) from exc

        for k in range(len(content_sims)):
            left_idx = content_indices[k]
            right_idx = content_indices[k + 1]
            # Record semantic similarity only when the content units are directly adjacent.
            if right_idx == left_idx + 1:
                sim = content_sims[k]
                gap_similarities[left_idx] = sim
                gap_boundaries[left_idx] = sim < threshold

    grouped_chunks = _group_and_overlap_units(
        units,
        gap_similarities,
        gap_boundaries,
        max_size=max_size,
        pref_min=pref_min,
        max_overlap=max_overlap,
    )

    return _build_semantic_chunk_records(
        cleaned_text,
        page_record,
        grouped_chunks,
        units,
        gap_similarities,
        gap_boundaries,
        cfg,
        cfg_file_sha,
        provider.metadata,
        exec_fp,
    )


__all__ = [
    "DEFAULT_OVERSIZED_FALLBACK_POLICY",
    "DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH",
    "DEFAULT_SENTENCE_SEGMENTATION_POLICY",
    "DEFAULT_WHITESPACE_HANDLING_POLICY",
    "HISTORICAL_SEMANTIC_CHUNKING_CONFIG_PATH",
    "STRATEGY_SEMANTIC",
    "SUPPORTED_SEMANTIC_SCHEMA_VERSIONS",
    "SemanticChunkingError",
    "SemanticConfigError",
    "SemanticProviderGuardError",
    "chunk_page_semantically",
    "compute_semantic_execution_fingerprint",
    "guard_real_corpus_semantic_execution",
    "load_semantic_chunking_config",
    "validate_semantic_configuration",
]
