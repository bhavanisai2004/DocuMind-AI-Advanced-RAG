"""Deterministic, conservative, evidence-preserving text preprocessing for DocuMind AI (M02-C).

All preprocessing transformations use Python standard library modules exclusively and keep
original M01 and M02-B artifacts completely immutable. Every transformation tracks exact
counts and composable zero-based, half-open Unicode code-point offset mappings so any
cleaned passage can be mapped back to its exact raw extracted span.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
import unicodedata

from app.ingestion.document_validator import (
    DEFAULT_BASELINE_PATH as VALIDATOR_DEFAULT_BASELINE_PATH,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MANIFEST_FILENAME,
    PathSecurityError,
    _atomic_write_json,
    _is_link_or_reparse_point,
    _is_non_bool_int,
    calculate_sha256,
    verify_against_frozen_baseline,
)
from app.ingestion.pdf_extractor import (
    DEFAULT_APPROVED_EXTRACTED_DIR,
    DEFAULT_EXTRACTION_MANIFEST_PATH as EXTRACTOR_DEFAULT_EXTRACTION_MANIFEST_PATH,
    DEFAULT_PAGES_JSONL_PATH as EXTRACTOR_DEFAULT_PAGES_JSONL_PATH,
    PAGE_STATUS_FAILED as SOURCE_PAGE_STATUS_FAILED,
    _resolve_inside_workspace,
    _resolve_workspace_root,
    _safe_workspace_relative_posix,
    load_and_validate_document_manifest,
    verify_extraction_artifacts,
)

PREPROCESSING_SCHEMA_VERSION = "1.0.0"

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_DOCUMENT_MANIFEST_PATH = Path("data/processed") / DEFAULT_MANIFEST_FILENAME
DEFAULT_BASELINE_PATH = VALIDATOR_DEFAULT_BASELINE_PATH
DEFAULT_EXTRACTED_DIR = DEFAULT_APPROVED_EXTRACTED_DIR
DEFAULT_EXTRACTED_PAGES_PATH = EXTRACTOR_DEFAULT_PAGES_JSONL_PATH
DEFAULT_EXTRACTION_MANIFEST_PATH = EXTRACTOR_DEFAULT_EXTRACTION_MANIFEST_PATH
DEFAULT_CONFIG_PATH = Path("configs/preprocessing_config.json")

DEFAULT_APPROVED_PREPROCESSED_DIR = Path("data/processed/preprocessed")
DEFAULT_PREPROCESSED_PAGES_PATH = DEFAULT_APPROVED_PREPROCESSED_DIR / "preprocessed_pages.jsonl"
DEFAULT_PREPROCESSING_MANIFEST_PATH = (
    DEFAULT_APPROVED_PREPROCESSED_DIR / "preprocessing_manifest.json"
)
DEFAULT_QUALITY_REPORT_PATH = DEFAULT_APPROVED_PREPROCESSED_DIR / "text_quality_report.json"

PAGE_PREP_STATUS_CLEANED = "PREPROCESSED"
PAGE_PREP_STATUS_CLEANED_WITH_WARNINGS = "PREPROCESSED_WITH_WARNINGS"
PAGE_PREP_STATUS_EMPTY = "EMPTY_OR_WHITESPACE"
PAGE_PREP_STATUS_FAILED_SOURCE = "SOURCE_EXTRACTION_FAILED"
VALID_PAGE_PREP_STATUSES = frozenset(
    {
        PAGE_PREP_STATUS_CLEANED,
        PAGE_PREP_STATUS_CLEANED_WITH_WARNINGS,
        PAGE_PREP_STATUS_EMPTY,
        PAGE_PREP_STATUS_FAILED_SOURCE,
    }
)

CORPUS_PREP_STATUS_OK = "PREPROCESSED_OK"
CORPUS_PREP_STATUS_WITH_WARNINGS = "PREPROCESSED_WITH_WARNINGS"
CORPUS_PREP_STATUS_PARTIAL = "PARTIALLY_PREPROCESSED"
CORPUS_PREP_STATUS_FAILED = "PREPROCESSING_FAILED"

PREPROCESSING_ARTIFACT_VERIFIED = "VERIFIED"
PREPROCESSING_ARTIFACT_NOT_READY = "NOT_READY"

SUPPORTED_UNICODE_FORMS = frozenset({"NFC", "NFKC", "NFD", "NFKD", "NONE"})
PROTECTED_EXACT_FILENAMES = frozenset(
    {
        "document_manifest.json",
        "frozen_corpus_baseline.json",
        "extracted_pages.jsonl",
        "extraction_manifest.json",
        "preprocessing_config.json",
    }
)

DEFAULT_LATIN_LIGATURE_MAP: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

KNOWN_MATH_PUA_CODEPOINTS: frozenset[str] = frozenset(
    {
        "\uf8ee",
        "\uf8ef",
        "\uf8f0",
        "\uf8f1",
        "\uf8f2",
        "\uf8f3",
        "\uf8f9",
        "\uf8fa",
        "\uf8fb",
    }
)

HYPHEN_WRAP_PATTERN = re.compile(r"([A-Za-z]{2,})-\n([A-Za-z]{2,})")
WEB_ANCHOR_PATTERN = re.compile(r"[\u00a0 ]?\(#[^)\s]+\)")
GREEK_AND_MATH_ALPHA_PATTERN = re.compile(r"[\u0370-\u03ff\U0001d400-\U0001d7ff]")
MATH_OPS_SUPER_SUB_PATTERN = re.compile(
    r"[\u2200-\u22ff\u2190-\u21ff\u2070-\u209f\u00b2\u00b3\u00b9\u00d7\u00f7\u00b1]"
)
ZERO_WIDTH_CODEPOINTS = frozenset({"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"})
EXOTIC_SPACE_CODEPOINTS = frozenset(
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
)

SpanSegment = tuple[int, int, int, int, str]


class PreprocessingConfigError(ValueError):
    """Raised when preprocessing configuration is missing, malformed, or unsafe."""


class PreprocessingError(RuntimeError):
    """Raised when corpus preconditions, inputs, or artifact verification fail."""


class PreprocessingWriteError(ValueError):
    """Raised when preprocessing output path resolution or artifact publication fails."""


class TransformationTracker:
    """Mutable accumulator recording per-operation counts across one or more pages."""

    TRACKED_FIELDS: tuple[str, ...] = (
        "line_ending_normalizations",
        "unicode_nfc_changes",
        "latin_ligature_replacements",
        "pua_explicit_replacements",
        "pua_generic_removals",
        "control_char_explicit_replacements",
        "unexpected_control_char_removals",
        "zero_width_char_removals",
        "soft_hyphen_removals",
        "nbsp_replacements",
        "horizontal_whitespace_normalizations",
        "tab_replacements",
        "line_leading_whitespace_trims",
        "line_trailing_whitespace_trims",
        "excessive_blank_line_collapses",
        "edge_whitespace_trims",
        "aggressive_dehyphenations",
    )

    def __init__(self) -> None:
        self._counts: dict[str, int] = {field: 0 for field in self.TRACKED_FIELDS}

    def add(self, field: str, delta: int) -> None:
        """Increment counter `field` by non-negative integer `delta`."""
        if field not in self._counts:
            raise KeyError(f"Unknown tracked transformation field: {field!r}")
        if not _is_non_bool_int(delta) or delta < 0:
            raise ValueError(f"delta for {field!r} must be a non-negative integer, got {delta!r}.")
        self._counts[field] += delta

    def merge(self, counts: dict[str, int]) -> None:
        """Accumulate counts from another page or document summary dictionary."""
        for field in self.TRACKED_FIELDS:
            value = counts.get(field, 0)
            if _is_non_bool_int(value) and value > 0:
                self._counts[field] += value

    def total(self) -> int:
        """Return total transformation operations recorded."""
        return sum(self._counts.values())

    def to_dict(self) -> dict[str, int]:
        """Return a JSON-ready copy including ``total_transformations``."""
        payload = dict(self._counts)
        payload["total_transformations"] = self.total()
        return payload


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


def _is_unexpected_control_char(ch: str) -> bool:
    code = ord(ch)
    return (code < 32 and ch not in ("\n", "\r", "\t")) or code == 127 or (128 <= code <= 159)


def _coalesce_segments(segments: list[SpanSegment]) -> list[SpanSegment]:
    """Merge adjacent ``unchanged`` segments to keep mappings maximally compact."""
    coalesced: list[SpanSegment] = []
    for seg in segments:
        o0, o1, c0, c1, op = seg
        if o0 == o1 and c0 == c1:
            continue
        if (
            coalesced
            and op == "unchanged"
            and coalesced[-1][4] == "unchanged"
            and coalesced[-1][1] == o0
            and coalesced[-1][3] == c0
        ):
            prev = coalesced[-1]
            coalesced[-1] = (prev[0], o1, prev[2], c1, "unchanged")
        else:
            coalesced.append(seg)
    return coalesced


def _identity_mapping(length: int) -> list[SpanSegment]:
    if length <= 0:
        return []
    return [(0, length, 0, length, "unchanged")]


def _apply_edits_with_segments(
    source_text: str,
    edits: list[tuple[int, int, str, str]],
) -> tuple[str, list[SpanSegment]]:
    """Apply sorted non-overlapping `(s, e, repl, op)` edits, returning `(out_text, segments)`."""
    if not edits:
        return source_text, _identity_mapping(len(source_text))

    out_parts: list[str] = []
    segments: list[SpanSegment] = []
    orig_pos = 0
    clean_pos = 0

    for s, e, repl, op in edits:
        if s < orig_pos or e < s or e > len(source_text):
            raise ValueError(f"Overlapping or out-of-range edit span ({s}, {e}) at pos {orig_pos}.")
        if s > orig_pos:
            gap = source_text[orig_pos:s]
            out_parts.append(gap)
            segments.append((orig_pos, s, clean_pos, clean_pos + len(gap), "unchanged"))
            clean_pos += len(gap)
        out_parts.append(repl)
        segments.append((s, e, clean_pos, clean_pos + len(repl), op))
        clean_pos += len(repl)
        orig_pos = e

    if orig_pos < len(source_text):
        tail = source_text[orig_pos:]
        out_parts.append(tail)
        segments.append((orig_pos, len(source_text), clean_pos, clean_pos + len(tail), "unchanged"))

    return "".join(out_parts), _coalesce_segments(segments)


def compose_offset_mappings(
    map_ab: list[SpanSegment],
    map_bc: list[SpanSegment],
    len_a: int,
    len_b: int,
    len_c: int,
) -> list[SpanSegment]:
    """Compose monotonic span mappings ``A -> B`` and ``B -> C`` into ``A -> C``.

    Preserves exact 1:1 sub-slicing inside ``unchanged`` regions while safely merging
    atomic edits (one-to-many expansions, many-to-one Unicode compositions, and removals)
    so the resulting segments form a strictly ordered, valid partition of ``[0, len_a)``
    and ``[0, len_c)``.
    """
    if len_a == 0 and len_b == 0 and len_c == 0:
        return []
    if not map_ab and len_a == 0:
        return [(0, 0, seg[2], seg[3], seg[4]) for seg in map_bc]
    if not map_bc and len_c == 0:
        return [(seg[0], seg[1], 0, 0, seg[4]) for seg in map_ab]

    # Fast paths when either stage performed no modifications.
    if len(map_ab) == 1 and map_ab[0][4] == "unchanged" and len_a == len_b:
        return list(map_bc)
    if len(map_bc) == 1 and map_bc[0][4] == "unchanged" and len_b == len_c:
        return list(map_ab)

    # Cut `map_ab` cleanly whenever a cut position on `B` falls inside a linear `unchanged` run.
    ab_cuts: set[int] = set()
    for b0, b1, _, _, _ in map_bc:
        ab_cuts.add(b0)
        ab_cuts.add(b1)

    split_ab: list[SpanSegment] = []
    for a0, a1, b0, b1, op in map_ab:
        if op == "unchanged" and b1 > b0:
            delta = a0 - b0
            inner_cuts = sorted(c for c in ab_cuts if b0 < c < b1)
            cur = b0
            for c in inner_cuts:
                split_ab.append((cur + delta, c + delta, cur, c, "unchanged"))
                cur = c
            split_ab.append((cur + delta, b1 + delta, cur, b1, "unchanged"))
        else:
            split_ab.append((a0, a1, b0, b1, op))

    bc_cuts: set[int] = set()
    for _, _, b0, b1, _ in split_ab:
        bc_cuts.add(b0)
        bc_cuts.add(b1)

    split_bc: list[SpanSegment] = []
    for b0, b1, c0, c1, op in map_bc:
        if op == "unchanged" and b1 > b0:
            delta = c0 - b0
            inner_cuts = sorted(c for c in bc_cuts if b0 < c < b1)
            cur = b0
            for c in inner_cuts:
                split_bc.append((cur, c, cur + delta, c + delta, "unchanged"))
                cur = c
            split_bc.append((cur, b1, cur + delta, b1 + delta, "unchanged"))
        else:
            split_bc.append((b0, b1, c0, c1, op))

    # Any non-unchanged boundary cuts that landed inside an atomic edit on either side expand into a minimal
    # synchronized boundary list on B (where all non-unchanged intervals stay unsplit).
    # Build merged groups walking B monotonically with two indices.
    merged: list[SpanSegment] = []
    i = 0
    j = 0
    n_ab = len(split_ab)
    n_bc = len(split_bc)

    while i < n_ab or j < n_bc:
        # Handle pure deleted runs on A->B (`b0 == b1`) only when we are at that exact B point.
        if i < n_ab and split_ab[i][2] == split_ab[i][3]:
            a0, a1, b_pt, _, op = split_ab[i]
            # Wait if `split_bc[j]` is strictly an atomic edit whose interior strictly contains b_pt:
            if j < n_bc and split_bc[j][0] < b_pt < split_bc[j][1]:
                pass  # Fall through to group alignment
            else:
                c_pt = split_bc[j][2] if j < n_bc else len_c
                merged.append((a0, a1, c_pt, c_pt, op))
                i += 1
                continue

        # Handle pure insertions on B->C (`b0 == b1`) similarly.
        if j < n_bc and split_bc[j][0] == split_bc[j][1]:
            b_pt, _, c0, c1, op = split_bc[j]
            if i < n_ab and split_ab[i][2] < b_pt < split_ab[i][3]:
                pass
            else:
                a_pt = split_ab[i][0] if i < n_ab else len_a
                merged.append((a_pt, a_pt, c0, c1, op))
                j += 1
                continue

        if i < n_ab and j < n_bc and split_ab[i][2] == split_bc[j][0] and split_ab[i][3] == split_bc[j][1]:
            a0, a1, _, _, op_ab = split_ab[i]
            _, _, c0, c1, op_bc = split_bc[j]
            if op_ab == "unchanged" and op_bc == "unchanged":
                op = "unchanged"
            elif op_ab == "unchanged":
                op = op_bc
            elif op_bc == "unchanged":
                op = op_ab
            else:
                op = f"{op_ab}+{op_bc}" if op_ab != op_bc else op_ab
            merged.append((a0, a1, c0, c1, op))
            i += 1
            j += 1
            continue

        # Otherwise synchronize an atomic multi-interval block where non-unchanged spans cross B boundaries.
        a_start = split_ab[i][0] if i < n_ab else len_a
        c_start = split_bc[j][2] if j < n_bc else len_c
        b_cur_end = max(
            split_ab[i][3] if i < n_ab else len_b,
            split_bc[j][1] if j < n_bc else len_b,
        )
        a_end = a_start
        c_end = c_start
        ops: list[str] = []

        while True:
            progressed = False
            while i < n_ab and split_ab[i][2] < b_cur_end:
                a_end = max(a_end, split_ab[i][1])
                if split_ab[i][3] > b_cur_end:
                    b_cur_end = split_ab[i][3]
                if split_ab[i][4] != "unchanged":
                    ops.append(split_ab[i][4])
                i += 1
                progressed = True
            while j < n_bc and split_bc[j][0] < b_cur_end:
                c_end = max(c_end, split_bc[j][3])
                if split_bc[j][1] > b_cur_end:
                    b_cur_end = split_bc[j][1]
                if split_bc[j][4] != "unchanged":
                    ops.append(split_bc[j][4])
                j += 1
                progressed = True
            if not progressed:
                break

        unique_ops = list(dict.fromkeys(ops)) or ["composite_edit"]
        merged.append((a_start, a_end, c_start, c_end, "+".join(unique_ops)))

    return _coalesce_segments(merged)


def validate_offset_mapping(
    span_mapping: dict[str, Any],
    orig_len: int,
    clean_len: int,
) -> list[str]:
    """Validate that a character-span mapping strictly partitions ``[0, orig_len)`` and ``[0, clean_len)``."""
    errors: list[str] = []
    if not isinstance(span_mapping, dict):
        return ["span_mapping must be a dictionary."]
    if span_mapping.get("original_length") != orig_len:
        errors.append(
            f"span_mapping original_length mismatch: map={span_mapping.get('original_length')}, expected={orig_len}."
        )
    if span_mapping.get("cleaned_length") != clean_len:
        errors.append(
            f"span_mapping cleaned_length mismatch: map={span_mapping.get('cleaned_length')}, expected={clean_len}."
        )
    segments = span_mapping.get("segments")
    if not isinstance(segments, list):
        errors.append("span_mapping segments must be a list.")
        return errors

    if span_mapping.get("segment_count") != len(segments):
        errors.append("span_mapping segment_count does not equal len(segments).")

    cur_o = 0
    cur_c = 0
    for idx, seg in enumerate(segments):
        if not isinstance(seg, (list, tuple)) or len(seg) != 5:
            errors.append(f"span_mapping segment[{idx}] must be a 5-element tuple/list.")
            return errors
        o0, o1, c0, c1, op = seg
        for val in (o0, o1, c0, c1):
            if not _is_non_bool_int(val):
                errors.append(f"span_mapping segment[{idx}] has non-integer offset.")
                return errors
        if not isinstance(op, str) or not op:
            errors.append(f"span_mapping segment[{idx}] has invalid operation label.")
        if o0 != cur_o:
            errors.append(f"span_mapping segment[{idx}] original gap/overlap: expected o0={cur_o}, got {o0}.")
        if c0 != cur_c:
            errors.append(f"span_mapping segment[{idx}] cleaned gap/overlap: expected c0={cur_c}, got {c0}.")
        if o1 < o0 or o1 > orig_len:
            errors.append(f"span_mapping segment[{idx}] invalid original range [{o0}, {o1}).")
        if c1 < c0 or c1 > clean_len:
            errors.append(f"span_mapping segment[{idx}] invalid cleaned range [{c0}, {c1}).")
        if op == "unchanged" and (o1 - o0) != (c1 - c0):
            errors.append(f"span_mapping segment[{idx}] 'unchanged' length mismatch.")
        cur_o = o1
        cur_c = c1

    if cur_o != orig_len:
        errors.append(f"span_mapping does not end at orig_len={orig_len} (ended at {cur_o}).")
    if cur_c != clean_len:
        errors.append(f"span_mapping does not end at clean_len={clean_len} (ended at {cur_c}).")
    return errors


def recover_original_span(
    span_mapping: dict[str, Any],
    clean_start: int,
    clean_end: int,
) -> tuple[int, int]:
    """Recover the bounding ``[orig_start, orig_end)`` code-point span for ``[clean_start, clean_end)``."""
    clean_len = int(span_mapping["cleaned_length"])
    orig_len = int(span_mapping["original_length"])
    if not _is_non_bool_int(clean_start) or not _is_non_bool_int(clean_end):
        raise ValueError("clean_start and clean_end must be integers.")
    if clean_start < 0 or clean_end < clean_start or clean_end > clean_len:
        raise ValueError(
            f"Cleaned span [{clean_start}, {clean_end}) out of bounds for cleaned_length={clean_len}."
        )

    segments: list[list[Any]] = span_mapping["segments"]
    if not segments:
        return (0, 0)

    if clean_start == clean_end:
        for o0, o1, c0, c1, op in segments:
            if c0 <= clean_start <= c1:
                if c0 == c1 == clean_start:
                    return (o0, o1)
                if op == "unchanged":
                    pt = o0 + (clean_start - c0)
                    return (pt, pt)
                if clean_start == c0:
                    return (o0, o0)
                if clean_start == c1:
                    return (o1, o1)
                return (o0, o1)
        return (orig_len, orig_len)

    covered_orig_starts: list[int] = []
    covered_orig_ends: list[int] = []

    for o0, o1, c0, c1, op in segments:
        # Include any non-empty clean segment intersecting [clean_start, clean_end),
        # AND any zero-length deleted segment sitting strictly inside (clean_start, clean_end).
        if c1 > c0:
            ov_s = max(clean_start, c0)
            ov_e = min(clean_end, c1)
            if ov_s < ov_e:
                if op == "unchanged":
                    covered_orig_starts.append(o0 + (ov_s - c0))
                    covered_orig_ends.append(o0 + (ov_e - c0))
                else:
                    covered_orig_starts.append(o0)
                    covered_orig_ends.append(o1)
        elif clean_start < c0 < clean_end:
            covered_orig_starts.append(o0)
            covered_orig_ends.append(o1)

    if not covered_orig_starts:
        return (0, 0)
    return (min(covered_orig_starts), max(covered_orig_ends))


def load_and_validate_preprocessing_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    workspace_root: Path | None = None,
) -> tuple[dict[str, Any], str, Path]:
    """Safely load and strictly validate ``preprocessing_config.json``."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    resolved_cfg = _resolve_inside_workspace(
        config_path,
        workspace_resolved,
        label="Preprocessing config",
    )
    if not resolved_cfg.exists() or _is_link_or_reparse_point(resolved_cfg) or not resolved_cfg.is_file():
        raise PreprocessingConfigError(
            f"Preprocessing configuration file is missing or unsafe: {resolved_cfg.name}"
        )
    try:
        config_sha = calculate_sha256(resolved_cfg, chunk_size=DEFAULT_CHUNK_SIZE)
        cfg = json.loads(resolved_cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PreprocessingConfigError(
            f"Unable to read valid UTF-8 JSON preprocessing configuration ({type(exc).__name__}): {exc}"
        ) from exc

    if not isinstance(cfg, dict):
        raise PreprocessingConfigError("Preprocessing configuration JSON root must be an object.")

    required_str_keys = ("preprocessing_config_version", "preprocessing_schema_version")
    for key in required_str_keys:
        val = cfg.get(key)
        if not isinstance(val, str) or not val.strip():
            raise PreprocessingConfigError(f"Config key '{key}' must be a non-empty string.")

    norm_form = cfg.get("unicode_normalization_form")
    if not isinstance(norm_form, str) or norm_form not in SUPPORTED_UNICODE_FORMS:
        raise PreprocessingConfigError(
            f"Invalid unicode_normalization_form={norm_form!r}; expected one of {sorted(SUPPORTED_UNICODE_FORMS)}."
        )

    bool_keys = (
        "convert_latin_ligatures",
        "replace_non_breaking_spaces",
        "normalize_line_endings",
        "normalize_horizontal_whitespace",
        "collapse_tabs_to_single_space",
        "preserve_line_indentation",
        "trim_line_leading_whitespace",
        "trim_line_trailing_whitespace",
        "strip_page_leading_trailing_whitespace",
        "remove_all_pua_characters",
        "remove_unexpected_control_characters",
        "remove_zero_width_characters",
        "remove_soft_hyphens",
        "enable_aggressive_dehyphenation",
        "remove_detected_headers_footers",
        "remove_web_anchors",
        "lowercase_text",
        "stemming_or_lemmatization",
    )
    for key in bool_keys:
        if key not in cfg or not isinstance(cfg[key], bool):
            raise PreprocessingConfigError(f"Config key '{key}' must be a boolean.")

    if cfg["lowercase_text"] or cfg["stemming_or_lemmatization"]:
        raise PreprocessingConfigError(
            "Destructive global lowercasing/stemming/lemmatization is prohibited for DocuMind AI RAG."
        )

    max_blanks = cfg.get("max_consecutive_blank_lines")
    if not _is_non_bool_int(max_blanks) or max_blanks < 0 or max_blanks > 10:
        raise PreprocessingConfigError(
            f"Config 'max_consecutive_blank_lines' must be an int in [0, 10], got {max_blanks!r}."
        )

    ratio = cfg.get("large_text_reduction_warning_ratio")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not (0.0 < float(ratio) <= 1.0):
        raise PreprocessingConfigError(
            f"Config 'large_text_reduction_warning_ratio' must be a number in (0, 1], got {ratio!r}."
        )

    for map_key in (
        "latin_ligature_map",
        "pua_explicit_replacements",
        "control_char_explicit_replacements",
    ):
        mapping = cfg.get(map_key)
        if not isinstance(mapping, dict):
            raise PreprocessingConfigError(f"Config key '{map_key}' must be a JSON object.")
        for k, v in mapping.items():
            if not isinstance(k, str) or len(k) != 1 or not isinstance(v, str):
                raise PreprocessingConfigError(
                    f"Config mapping '{map_key}' entries must map 1-char strings to replacement strings."
                )

    op_order = cfg.get("operation_order")
    if not isinstance(op_order, list) or not op_order or not all(isinstance(x, str) for x in op_order):
        raise PreprocessingConfigError("Config key 'operation_order' must be a non-empty list of strings.")

    return cfg, config_sha, resolved_cfg


def normalize_line_endings(text: str) -> tuple[str, list[SpanSegment], int]:
    """Step 1: Convert CRLF (`\\r\\n`) and lone CR (`\\r`) into LF (`\\n`)."""
    edits: list[tuple[int, int, str, str]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                edits.append((i, i + 2, "\n", "line_ending"))
                i += 2
            else:
                edits.append((i, i + 1, "\n", "line_ending"))
                i += 1
        else:
            i += 1
    out_text, segs = _apply_edits_with_segments(text, edits)
    return out_text, segs, len(edits)


def apply_unicode_normalization(
    text: str,
    form: str = "NFC",
) -> tuple[str, list[SpanSegment], int]:
    """Step 2: Apply conservative Unicode normalization (`NFC` by default) with exact span tracking."""
    if form not in SUPPORTED_UNICODE_FORMS:
        raise PreprocessingConfigError(f"Unsupported Unicode normalization form: {form!r}")
    if form == "NONE" or not text:
        return text, _identity_mapping(len(text)), 0

    full_normalized = unicodedata.normalize(form, text)
    if full_normalized == text:
        return text, _identity_mapping(len(text)), 0

    # Partition at starter boundaries so cluster-by-cluster normalization matches global normalization cleanly.
    n = len(text)
    boundaries: list[int] = [0]
    for idx in range(1, n):
        ch = text[idx]
        code = ord(ch)
        is_combining_or_jamo = (
            unicodedata.combining(ch) != 0
            or (0x1100 <= code <= 0x11FF)
            or (0x0E30 <= code <= 0x0E4E)
        )
        if not is_combining_or_jamo:
            # Verify previous char won't fuse with next char (e.g. halfwidth katakana voiced marks).
            prev_cluster = text[boundaries[-1] : idx]
            if (
                unicodedata.normalize(form, prev_cluster) + unicodedata.normalize(form, ch)
                == unicodedata.normalize(form, prev_cluster + ch)
            ):
                boundaries.append(idx)
    boundaries.append(n)

    segments: list[SpanSegment] = []
    out_parts: list[str] = []
    clean_pos = 0
    changes = 0
    op_label = f"unicode_{form.lower()}"

    for b_idx in range(len(boundaries) - 1):
        s = boundaries[b_idx]
        e = boundaries[b_idx + 1]
        chunk = text[s:e]
        norm_chunk = unicodedata.normalize(form, chunk)
        out_parts.append(norm_chunk)
        if norm_chunk == chunk:
            segments.append((s, e, clean_pos, clean_pos + len(norm_chunk), "unchanged"))
        else:
            segments.append((s, e, clean_pos, clean_pos + len(norm_chunk), op_label))
            changes += 1
        clean_pos += len(norm_chunk)

    reconstructed = "".join(out_parts)
    if reconstructed != full_normalized:
        # Rare cross-boundary decomposition fallback: single full-span edit preserves correctness cleanly.
        return full_normalized, [(0, n, 0, len(full_normalized), op_label)], changes or 1

    return reconstructed, _coalesce_segments(segments), changes


def convert_latin_ligatures(
    text: str,
    ligature_map: dict[str, str] | None = None,
) -> tuple[str, list[SpanSegment], int]:
    """Step 3: Expand configured Latin presentation-form ligatures (`ﬁ` -> `fi`, etc.)."""
    active_map = DEFAULT_LATIN_LIGATURE_MAP if ligature_map is None else ligature_map
    if not active_map or not text:
        return text, _identity_mapping(len(text)), 0

    edits: list[tuple[int, int, str, str]] = []
    for idx, ch in enumerate(text):
        repl = active_map.get(ch)
        if repl is not None:
            edits.append((idx, idx + 1, repl, "ligature"))
    out_text, segs = _apply_edits_with_segments(text, edits)
    return out_text, segs, len(edits)


def detect_unexpected_characters(
    text: str,
    *,
    pua_explicit_map: dict[str, str] | None = None,
    control_explicit_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Inspect text for PUA symbols, unexpected C0/C1 controls, zero-width/soft-hyphen/replacement chars, and math."""
    pua_map = {} if pua_explicit_map is None else pua_explicit_map
    ctrl_map = {} if control_explicit_map is None else control_explicit_map

    pua_configured_ui: Counter[str] = Counter()
    pua_math_delimiters: Counter[str] = Counter()
    pua_unknown: Counter[str] = Counter()
    unexpected_ctrl: Counter[str] = Counter()
    unexpected_ctrl_contexts: list[dict[str, str]] = []
    zero_width_counts: Counter[str] = Counter()
    soft_hyphen_count = 0
    replacement_char_count = 0
    nbsp_count = 0
    exotic_space_counts: Counter[str] = Counter()

    for idx, ch in enumerate(text):
        code = ord(ch)
        tag = f"U+{code:04X}"
        if 0xE000 <= code <= 0xF8FF:
            if ch in pua_map:
                pua_configured_ui[tag] += 1
            elif ch in KNOWN_MATH_PUA_CODEPOINTS:
                pua_math_delimiters[tag] += 1
            else:
                pua_unknown[tag] += 1
        elif _is_unexpected_control_char(ch):
            if ch not in ctrl_map:
                unexpected_ctrl[tag] += 1
                if len(unexpected_ctrl_contexts) < 10:
                    unexpected_ctrl_contexts.append(
                        {
                            "codepoint": tag,
                            "offset": str(idx),
                            "snippet": text[max(0, idx - 20) : idx + 25],
                        }
                    )
        elif ch == "\ufffd":
            replacement_char_count += 1
        elif ch in ZERO_WIDTH_CODEPOINTS:
            zero_width_counts[tag] += 1
        elif ch == "\u00ad":
            soft_hyphen_count += 1
        elif ch == "\u00a0":
            nbsp_count += 1
        elif ch in EXOTIC_SPACE_CODEPOINTS:
            exotic_space_counts[tag] += 1

    hyphen_wraps = HYPHEN_WRAP_PATTERN.findall(text)
    web_anchors = WEB_ANCHOR_PATTERN.findall(text)
    greek_matches = GREEK_AND_MATH_ALPHA_PATTERN.findall(text)
    math_op_matches = MATH_OPS_SUPER_SUB_PATTERN.findall(text)

    return {
        "pua_configured_icon_counts": dict(pua_configured_ui),
        "pua_known_math_delimiter_counts": dict(pua_math_delimiters),
        "pua_unknown_counts": dict(pua_unknown),
        "unexpected_control_char_counts": dict(unexpected_ctrl),
        "unexpected_control_char_contexts": unexpected_ctrl_contexts,
        "replacement_char_count": replacement_char_count,
        "zero_width_char_counts": dict(zero_width_counts),
        "soft_hyphen_count": soft_hyphen_count,
        "nbsp_count": nbsp_count,
        "exotic_space_counts": dict(exotic_space_counts),
        "hyphen_wrap_candidate_count": len(hyphen_wraps),
        "hyphen_wrap_samples": [f"{a}-{b}" for a, b in hyphen_wraps[:5]],
        "web_anchor_marker_count": len(web_anchors),
        "greek_and_math_alpha_count": len(greek_matches),
        "math_operator_super_sub_count": len(math_op_matches),
    }


def handle_conservative_noise(
    text: str,
    config: dict[str, Any],
) -> tuple[str, list[SpanSegment], dict[str, int]]:
    """Step 4: Apply explicitly configured PUA/control/optional noise rules without blind stripping."""
    pua_map: dict[str, str] = config["pua_explicit_replacements"]
    ctrl_map: dict[str, str] = config["control_char_explicit_replacements"]
    remove_all_pua = bool(config["remove_all_pua_characters"])
    remove_ctrl = bool(config["remove_unexpected_control_characters"])
    remove_zw = bool(config["remove_zero_width_characters"])
    remove_sh = bool(config["remove_soft_hyphens"])

    counts = {
        "pua_explicit_replacements": 0,
        "pua_generic_removals": 0,
        "control_char_explicit_replacements": 0,
        "unexpected_control_char_removals": 0,
        "zero_width_char_removals": 0,
        "soft_hyphen_removals": 0,
        "aggressive_dehyphenations": 0,
    }

    edits: list[tuple[int, int, str, str]] = []
    for idx, ch in enumerate(text):
        code = ord(ch)
        if 0xE000 <= code <= 0xF8FF:
            if ch in pua_map:
                edits.append((idx, idx + 1, pua_map[ch], "pua_explicit"))
                counts["pua_explicit_replacements"] += 1
            elif remove_all_pua:
                edits.append((idx, idx + 1, "", "pua_removed"))
                counts["pua_generic_removals"] += 1
        elif _is_unexpected_control_char(ch):
            if ch in ctrl_map:
                edits.append((idx, idx + 1, ctrl_map[ch], "control_explicit"))
                counts["control_char_explicit_replacements"] += 1
            elif remove_ctrl:
                edits.append((idx, idx + 1, "", "control_removed"))
                counts["unexpected_control_char_removals"] += 1
        elif remove_zw and ch in ZERO_WIDTH_CODEPOINTS:
            edits.append((idx, idx + 1, "", "zero_width_removed"))
            counts["zero_width_char_removals"] += 1
        elif remove_sh and ch == "\u00ad":
            edits.append((idx, idx + 1, "", "soft_hyphen_removed"))
            counts["soft_hyphen_removals"] += 1

    out_text, segs = _apply_edits_with_segments(text, edits)

    if config["enable_aggressive_dehyphenation"]:
        dehyph_edits: list[tuple[int, int, str, str]] = []
        for match in HYPHEN_WRAP_PATTERN.finditer(out_text):
            hyph_start = match.end(1)
            hyph_end = match.start(2)
            dehyph_edits.append((hyph_start, hyph_end, "", "dehyphenation"))
            counts["aggressive_dehyphenations"] += 1
        if dehyph_edits:
            out_text2, segs2 = _apply_edits_with_segments(out_text, dehyph_edits)
            segs = compose_offset_mappings(segs, segs2, len(text), len(out_text), len(out_text2))
            out_text = out_text2

    return out_text, segs, counts


def replace_non_breaking_spaces(text: str) -> tuple[str, list[SpanSegment], int]:
    """Step 5: Replace Unicode NO-BREAK SPACE (U+00A0) with a standard ASCII space (U+0020)."""
    edits: list[tuple[int, int, str, str]] = []
    for idx, ch in enumerate(text):
        if ch == "\u00a0":
            edits.append((idx, idx + 1, " ", "nbsp"))
    out_text, segs = _apply_edits_with_segments(text, edits)
    return out_text, segs, len(edits)


def normalize_horizontal_whitespace(
    text: str,
    *,
    collapse_tabs: bool = True,
    preserve_indentation: bool = True,
    trim_line_leading: bool = False,
    trim_line_trailing: bool = True,
) -> tuple[str, list[SpanSegment], dict[str, int]]:
    """Step 6: Collapse repeated inline spaces/tabs and trim line edges conservatively."""
    counts = {
        "horizontal_whitespace_normalizations": 0,
        "tab_replacements": 0,
        "line_leading_whitespace_trims": 0,
        "line_trailing_whitespace_trims": 0,
    }
    if not text:
        return text, [], counts

    edits: list[tuple[int, int, str, str]] = []
    n = len(text)
    line_start = 0

    while line_start <= n:
        nl_idx = text.find("\n", line_start)
        line_end = n if nl_idx == -1 else nl_idx

        # Measure leading horizontal whitespace `[ \t]*` on [line_start, line_end)
        p = line_start
        while p < line_end and text[p] in (" ", "\t"):
            p += 1

        content_end = line_end
        while content_end > p and text[content_end - 1] in (" ", "\t"):
            content_end -= 1

        # Case A: Line is completely whitespace (p == line_end). Trim if trim_line_trailing.
        if p == line_end:
            if line_end > line_start and trim_line_trailing:
                edits.append((line_start, line_end, "", "ws_blank_line_trim"))
                counts["line_trailing_whitespace_trims"] += 1
        else:
            # Handle leading whitespace on non-empty line [line_start, p)
            if p > line_start:
                lead_slice = text[line_start:p]
                if trim_line_leading:
                    edits.append((line_start, p, "", "ws_line_leading_trim"))
                    counts["line_leading_whitespace_trims"] += 1
                elif preserve_indentation:
                    if collapse_tabs and "\t" in lead_slice:
                        # Replace tab indentation conservatively with spaces only if tabs exist
                        repl = lead_slice.replace("\t", " ")
                        if "  " in repl and lead_slice.lstrip("\t") == "":
                            repl = " "
                        edits.append((line_start, p, repl, "ws_indent_tab"))
                        counts["tab_replacements"] += lead_slice.count("\t")
                elif len(lead_slice) > 1 or lead_slice == "\t":
                    edits.append((line_start, p, " ", "ws_horiz_collapse"))
                    counts["horizontal_whitespace_normalizations"] += 1
                    counts["tab_replacements"] += lead_slice.count("\t")

            # Collapse repeated inline horizontal runs or tabs strictly within [p, content_end)
            cur = p
            while cur < content_end:
                if text[cur] in (" ", "\t"):
                    run_end = cur + 1
                    while run_end < content_end and text[run_end] in (" ", "\t"):
                        run_end += 1
                    run_str = text[cur:run_end]
                    has_tab = "\t" in run_str
                    if len(run_str) > 1 or (collapse_tabs and has_tab):
                        edits.append((cur, run_end, " ", "ws_horiz_collapse"))
                        counts["horizontal_whitespace_normalizations"] += 1
                        if has_tab:
                            counts["tab_replacements"] += run_str.count("\t")
                    cur = run_end
                else:
                    cur += 1

            # Handle trailing horizontal whitespace [content_end, line_end)
            if content_end < line_end and trim_line_trailing:
                edits.append((content_end, line_end, "", "ws_line_trailing_trim"))
                counts["line_trailing_whitespace_trims"] += 1

        if nl_idx == -1:
            break
        line_start = nl_idx + 1

    out_text, segs = _apply_edits_with_segments(text, edits)
    return out_text, segs, counts


def normalize_excessive_blank_lines(
    text: str,
    max_consecutive_blank_lines: int = 1,
) -> tuple[str, list[SpanSegment], int]:
    """Step 7: Collapse runs of blank lines exceeding ``max_consecutive_blank_lines``."""
    if not text:
        return text, [], 0
    max_newlines = max_consecutive_blank_lines + 1
    pattern = re.compile(rf"\n{{{max_newlines + 1},}}")
    replacement = "\n" * max_newlines

    edits: list[tuple[int, int, str, str]] = []
    for match in pattern.finditer(text):
        edits.append((match.start(), match.end(), replacement, "blank_lines_collapsed"))
    out_text, segs = _apply_edits_with_segments(text, edits)
    return out_text, segs, len(edits)


def normalize_leading_trailing_whitespace(
    text: str,
    *,
    strip_edges: bool = True,
) -> tuple[str, list[SpanSegment], int]:
    """Step 8: Trim leading and trailing whitespace across page boundaries."""
    if not strip_edges or not text:
        return text, _identity_mapping(len(text)), 0

    n = len(text)
    left = 0
    while left < n and text[left].isspace():
        left += 1
    right = n
    while right > left and text[right - 1].isspace():
        right -= 1

    edits: list[tuple[int, int, str, str]] = []
    if left > 0:
        edits.append((0, left, "", "edge_ws_leading"))
    if right < n:
        edits.append((right, n, "", "edge_ws_trailing"))
    out_text, segs = _apply_edits_with_segments(text, edits)
    return out_text, segs, len(edits)


def compute_text_quality_metrics(
    original_text: str,
    cleaned_text: str,
    *,
    transformation_counts: dict[str, int],
    remaining_anomalies: dict[str, Any],
    warning_count: int,
    large_reduction_ratio: float = 0.15,
) -> dict[str, Any]:
    """Compute quantitative before-and-after text quality metrics for a single page."""
    orig_chars = len(original_text)
    clean_chars = len(cleaned_text)
    orig_non_ws = sum(1 for ch in original_text if not ch.isspace())
    clean_non_ws = sum(1 for ch in cleaned_text if not ch.isspace())
    orig_words = len(original_text.split())
    clean_words = len(cleaned_text.split())

    length_delta = clean_chars - orig_chars
    reduction_ratio = (
        round((orig_chars - clean_chars) / orig_chars, 6)
        if orig_chars > 0 and clean_chars < orig_chars
        else 0.0
    )

    remaining_suspicious = {
        "pua_remaining_total": (
            sum(remaining_anomalies.get("pua_known_math_delimiter_counts", {}).values())
            + sum(remaining_anomalies.get("pua_unknown_counts", {}).values())
            + sum(remaining_anomalies.get("pua_configured_icon_counts", {}).values())
        ),
        "unexpected_control_chars": sum(
            remaining_anomalies.get("unexpected_control_char_counts", {}).values()
        ),
        "replacement_chars": remaining_anomalies.get("replacement_char_count", 0),
        "zero_width_chars": sum(remaining_anomalies.get("zero_width_char_counts", {}).values()),
        "soft_hyphens": remaining_anomalies.get("soft_hyphen_count", 0),
    }

    return {
        "original_character_count": orig_chars,
        "cleaned_character_count": clean_chars,
        "original_non_whitespace_character_count": orig_non_ws,
        "cleaned_non_whitespace_character_count": clean_non_ws,
        "original_word_count": orig_words,
        "cleaned_word_count": clean_words,
        "text_length_delta": length_delta,
        "text_length_reduction_ratio": reduction_ratio,
        "large_reduction_flagged": reduction_ratio >= large_reduction_ratio,
        "is_empty_or_whitespace": clean_non_ws == 0,
        "total_transformations": transformation_counts.get("total_transformations", 0),
        "remaining_suspicious_counts": remaining_suspicious,
        "unresolved_warning_count": warning_count,
    }


def _apply_configured_pipeline(
    original_text: str,
    config: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, int]]:
    """Run the ordered M02-C pipeline on a single raw text string and compose exact spans."""
    tracker = TransformationTracker()
    orig_len = len(original_text)
    cur_text = original_text
    cur_map = _identity_mapping(orig_len)

    def _compose_step(next_text: str, step_map: list[SpanSegment]) -> None:
        nonlocal cur_text, cur_map
        cur_map = compose_offset_mappings(
            cur_map, step_map, orig_len, len(cur_text), len(next_text)
        )
        cur_text = next_text

    # 1. Line endings
    if config["normalize_line_endings"]:
        nxt, segs, cnt = normalize_line_endings(cur_text)
        tracker.add("line_ending_normalizations", cnt)
        _compose_step(nxt, segs)

    # 2. Unicode normalization (NFC default)
    norm_form = config["unicode_normalization_form"]
    if norm_form != "NONE":
        nxt, segs, cnt = apply_unicode_normalization(cur_text, form=norm_form)
        tracker.add("unicode_nfc_changes", cnt)
        _compose_step(nxt, segs)

    # 3. Latin presentation-form ligatures
    if config["convert_latin_ligatures"]:
        nxt, segs, cnt = convert_latin_ligatures(
            cur_text, ligature_map=config["latin_ligature_map"]
        )
        tracker.add("latin_ligature_replacements", cnt)
        _compose_step(nxt, segs)

    # 4. Conservative noise & explicit PUA/control replacements
    nxt, segs, noise_counts = handle_conservative_noise(cur_text, config)
    tracker.merge(noise_counts)
    _compose_step(nxt, segs)

    # 5. Non-breaking spaces U+00A0 -> ' '
    if config["replace_non_breaking_spaces"]:
        nxt, segs, cnt = replace_non_breaking_spaces(cur_text)
        tracker.add("nbsp_replacements", cnt)
        _compose_step(nxt, segs)

    # 6. Horizontal whitespace & line-edge trims
    if config["normalize_horizontal_whitespace"]:
        nxt, segs, ws_counts = normalize_horizontal_whitespace(
            cur_text,
            collapse_tabs=config["collapse_tabs_to_single_space"],
            preserve_indentation=config["preserve_line_indentation"],
            trim_line_leading=config["trim_line_leading_whitespace"],
            trim_line_trailing=config["trim_line_trailing_whitespace"],
        )
        tracker.merge(ws_counts)
        _compose_step(nxt, segs)

    # 7. Excessive blank lines
    nxt, segs, cnt = normalize_excessive_blank_lines(
        cur_text,
        max_consecutive_blank_lines=config["max_consecutive_blank_lines"],
    )
    tracker.add("excessive_blank_line_collapses", cnt)
    _compose_step(nxt, segs)

    # 8. Page boundary whitespace
    nxt, segs, cnt = normalize_leading_trailing_whitespace(
        cur_text,
        strip_edges=config["strip_page_leading_trailing_whitespace"],
    )
    tracker.add("edge_whitespace_trims", cnt)
    _compose_step(nxt, segs)

    removed_spans = sum(1 for _, _, c0, c1, _ in cur_map if c0 == c1)
    span_mapping: dict[str, Any] = {
        "format": "compact_half_open_codepoint_segments_v1",
        "original_length": orig_len,
        "cleaned_length": len(cur_text),
        "segment_count": len(cur_map),
        "removed_span_count": removed_spans,
        "segments": [list(seg) for seg in cur_map],
    }
    mapping_errors = validate_offset_mapping(span_mapping, orig_len, len(cur_text))
    if mapping_errors:
        raise PreprocessingError(
            "Internal offset-mapping invariant failed: " + "; ".join(mapping_errors)
        )

    return cur_text, span_mapping, tracker.to_dict()


def preprocess_page_record(
    page_record: dict[str, Any],
    config: dict[str, Any],
    config_sha256: str,
    *,
    doc_manifest_entry: dict[str, Any] | None = None,
    embedded_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Preprocess a single M02-B page JSONL record with full evidence mapping and diagnostics."""
    t0 = time.perf_counter()
    orig_text = page_record.get("text", "")
    if not isinstance(orig_text, str):
        orig_text = ""

    orig_status = str(page_record.get("page_status", ""))
    orig_text_sha = page_record.get("text_sha256")
    if orig_text_sha is None and orig_status != SOURCE_PAGE_STATUS_FAILED:
        orig_text_sha = hashlib.sha256(orig_text.encode("utf-8")).hexdigest()

    doc_meta = {} if doc_manifest_entry is None else doc_manifest_entry
    before_anomalies = detect_unexpected_characters(
        orig_text,
        pua_explicit_map=config["pua_explicit_replacements"],
        control_explicit_map=config["control_char_explicit_replacements"],
    )

    quality_warnings: list[str] = []

    if orig_status == SOURCE_PAGE_STATUS_FAILED:
        cleaned_text = ""
        span_mapping = {
            "format": "compact_half_open_codepoint_segments_v1",
            "original_length": len(orig_text),
            "cleaned_length": 0,
            "segment_count": 0 if len(orig_text) == 0 else 1,
            "removed_span_count": 0 if len(orig_text) == 0 else 1,
            "segments": [] if len(orig_text) == 0 else [[0, len(orig_text), 0, 0, "source_failed"]],
        }
        transform_counts = TransformationTracker().to_dict()
        after_anomalies = detect_unexpected_characters("")
        quality_warnings.append(
            f"Source page extraction failed ({page_record.get('extraction_error')}); skipped text preprocessing."
        )
        prep_status = PAGE_PREP_STATUS_FAILED_SOURCE
    else:
        cleaned_text, span_mapping, transform_counts = _apply_configured_pipeline(orig_text, config)
        after_anomalies = detect_unexpected_characters(
            cleaned_text,
            pua_explicit_map=config["pua_explicit_replacements"],
            control_explicit_map=config["control_char_explicit_replacements"],
        )

        if after_anomalies["pua_known_math_delimiter_counts"]:
            codes = ", ".join(sorted(after_anomalies["pua_known_math_delimiter_counts"]))
            total_m = sum(after_anomalies["pua_known_math_delimiter_counts"].values())
            quality_warnings.append(
                f"Preserved {total_m} Private Use Area mathematical delimiter glyph(s) ({codes}) "
                "used by PDF math vector/bracket notation; inspect before downstream symbol parsing."
            )
        if after_anomalies["pua_unknown_counts"]:
            codes = ", ".join(sorted(after_anomalies["pua_unknown_counts"]))
            total_u = sum(after_anomalies["pua_unknown_counts"].values())
            quality_warnings.append(
                f"Preserved {total_u} unmapped Private Use Area character(s) ({codes}); "
                "manual font inspection required before alteration."
            )
        if after_anomalies["unexpected_control_char_counts"]:
            codes = ", ".join(sorted(after_anomalies["unexpected_control_char_counts"]))
            total_c = sum(after_anomalies["unexpected_control_char_counts"].values())
            quality_warnings.append(
                f"Preserved {total_c} unexpected control character(s) ({codes}) that may reflect table/font symbols; review required."
            )
        if after_anomalies["replacement_char_count"] > 0:
            quality_warnings.append(
                f"Detected {after_anomalies['replacement_char_count']} Unicode replacement character(s) (U+FFFD)."
            )
        if after_anomalies["zero_width_char_counts"]:
            quality_warnings.append(
                f"Detected preserved zero-width character(s): {after_anomalies['zero_width_char_counts']}."
            )
        if after_anomalies["soft_hyphen_count"] > 0:
            quality_warnings.append(
                f"Detected {after_anomalies['soft_hyphen_count']} preserved soft hyphen(s) (U+00AD)."
            )

        ratio = (
            (len(orig_text) - len(cleaned_text)) / len(orig_text)
            if len(orig_text) > 0 and len(cleaned_text) < len(orig_text)
            else 0.0
        )
        if ratio >= float(config["large_text_reduction_warning_ratio"]):
            quality_warnings.append(
                f"Unexpectedly large text length reduction ({ratio:.1%}, {len(orig_text)} -> {len(cleaned_text)} chars); inspect for unintended content loss."
            )

        if sum(1 for ch in cleaned_text if not ch.isspace()) == 0:
            prep_status = PAGE_PREP_STATUS_EMPTY
            quality_warnings.append(
                "Cleaned page text is empty or whitespace-only (source extraction may be blank, graphical, or image-only)."
            )
        elif quality_warnings:
            prep_status = PAGE_PREP_STATUS_CLEANED_WITH_WARNINGS
        else:
            prep_status = PAGE_PREP_STATUS_CLEANED

    elapsed = round(time.perf_counter() - t0, 6)
    metrics = compute_text_quality_metrics(
        orig_text,
        cleaned_text,
        transformation_counts=transform_counts,
        remaining_anomalies=after_anomalies,
        warning_count=len(quality_warnings),
        large_reduction_ratio=float(config["large_text_reduction_warning_ratio"]),
    )
    metrics["preprocessing_duration_seconds"] = elapsed

    cleaned_sha256 = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()

    output_record: dict[str, Any] = {
        "preprocessing_schema_version": PREPROCESSING_SCHEMA_VERSION,
        "preprocessing_config_version": config["preprocessing_config_version"],
        "preprocessing_config_sha256": config_sha256,
        "document_id": page_record["document_id"],
        "page_id": page_record["page_id"],
        "filename": doc_meta.get("filename", page_record["source_filename"]),
        "source_filename": page_record["source_filename"],
        "relative_path": doc_meta.get("relative_path", page_record["source_relative_path"]),
        "source_relative_path": page_record["source_relative_path"],
        "source_sha256": page_record["source_sha256"],
        "page_number": page_record["page_number"],
        "page_number_basis": page_record.get(
            "page_number_basis", "1_based_physical_pdf_page_index"
        ),
        "total_document_pages": page_record["total_document_pages"],
        "title": doc_meta.get("title"),
        "title_verification_status": doc_meta.get("title_verification_status", "UNVERIFIED"),
        "document_type": doc_meta.get("document_type"),
        "publication_identifier": doc_meta.get("publication_identifier"),
        "source_url": doc_meta.get("source_url"),
        "source_verification_status": doc_meta.get("source_verification_status", "UNVERIFIED"),
        "license_status": doc_meta.get("license_status", "NOT_VERIFIED"),
        "embedded_metadata": embedded_metadata
        or {
            "authority": "UNVERIFIED_EMBEDDED_METADATA",
            "authoritative": False,
            "fields": {},
        },
        "original_extraction_status": orig_status,
        "original_text_sha256": orig_text_sha,
        "cleaned_text": cleaned_text,
        "cleaned_text_sha256": cleaned_sha256,
        "original_character_count": metrics["original_character_count"],
        "original_non_whitespace_character_count": metrics["original_non_whitespace_character_count"],
        "original_word_count": metrics["original_word_count"],
        "cleaned_character_count": metrics["cleaned_character_count"],
        "cleaned_non_whitespace_character_count": metrics["cleaned_non_whitespace_character_count"],
        "cleaned_word_count": metrics["cleaned_word_count"],
        "text_length_delta": metrics["text_length_delta"],
        "text_length_reduction_ratio": metrics["text_length_reduction_ratio"],
        "is_empty_or_whitespace": metrics["is_empty_or_whitespace"],
        "transformation_counts": transform_counts,
        "quality_warnings": quality_warnings,
        "preprocessing_status": prep_status,
        "span_mapping": span_mapping,
    }

    diagnostic: dict[str, Any] = {
        "page_id": page_record["page_id"],
        "document_id": page_record["document_id"],
        "before_anomalies": before_anomalies,
        "after_anomalies": after_anomalies,
        "metrics": metrics,
        "warnings": quality_warnings,
        "first_line": next((ln.strip() for ln in cleaned_text.splitlines() if ln.strip()), ""),
        "last_line": next(
            (ln.strip() for ln in reversed(cleaned_text.splitlines()) if ln.strip()), ""
        ),
        "bottom_two_lines": [
            ln.strip() for ln in cleaned_text.splitlines() if ln.strip()
        ][-2:],
    }
    return output_record, diagnostic


def _is_recognized_preprocessed_jsonl_file(candidate: Path) -> bool:
    required_keys = {
        "preprocessing_schema_version",
        "page_id",
        "document_id",
        "cleaned_text",
        "span_mapping",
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
                if line_no >= 20:
                    break
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return saw_record


def _is_recognized_preprocessing_manifest_file(candidate: Path) -> bool:
    required_keys = {
        "preprocessing_schema_version",
        "preprocessing_config_sha256",
        "inputs",
        "outputs",
        "documents",
    }
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and required_keys.issubset(data.keys())


def _is_recognized_quality_report_file(candidate: Path) -> bool:
    required_keys = {
        "preprocessing_schema_version",
        "anomaly_comparison_before_after",
        "corpus_quality_metrics",
        "documents",
    }
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and required_keys.issubset(data.keys())


def _resolve_single_output_target(
    target_path: Path,
    *,
    expected_suffix: str,
    approved_resolved: Path,
    raw_resolved: Path,
    m02b_extracted_resolved: Path,
    workspace_resolved: Path,
    overwrite: bool,
    recognized_checker: Any,
    label: str,
) -> Path:
    candidate = Path(target_path)
    if (
        not candidate.name
        or candidate.suffix.lower() != expected_suffix
        or not candidate.stem
        or (candidate.stem.startswith(".") and len(candidate.stem) <= 1)
    ):
        raise PreprocessingWriteError(
            f"{label} output filename must be a valid '{expected_suffix}' file, got '{candidate.name}'."
        )
    if candidate.name in PROTECTED_EXACT_FILENAMES:
        raise PreprocessingWriteError(
            f"Refusing to overwrite or target protected project file '{candidate.name}'."
        )

    lexical_abs = (
        Path(os.path.abspath(candidate))
        if candidate.is_absolute()
        else Path(os.path.abspath(workspace_resolved / candidate))
    )
    if _is_link_or_reparse_point(lexical_abs):
        raise PreprocessingWriteError(
            f"{label} output target '{candidate.name}' cannot be a symbolic link, junction, or reparse point."
        )
    for parent in lexical_abs.parents:
        if parent == workspace_resolved:
            break
        if _is_link_or_reparse_point(parent):
            raise PreprocessingWriteError(
                f"{label} output traverses a symbolic link, junction, or reparse point at '{parent.name}'."
            )

    try:
        resolved = (
            candidate if candidate.is_absolute() else workspace_resolved / candidate
        ).resolve(strict=False)
    except RuntimeError as exc:
        raise PreprocessingWriteError(
            f"Unable to safely resolve {label} output path '{candidate.name}'."
        ) from exc

    if not resolved.is_relative_to(workspace_resolved):
        raise PreprocessingWriteError(
            f"{label} output path '{candidate.name}' escapes the project workspace."
        )
    if resolved.is_relative_to(raw_resolved):
        raise PreprocessingWriteError(
            f"Refusing to write {label} inside raw documents directory '{raw_resolved.name}'."
        )
    if resolved.is_relative_to(m02b_extracted_resolved):
        raise PreprocessingWriteError(
            f"Refusing to write {label} inside immutable M02-B extracted directory '{m02b_extracted_resolved.name}'."
        )
    if not resolved.is_relative_to(approved_resolved):
        raise PreprocessingWriteError(
            f"{label} output path '{candidate.name}' must reside inside approved directory '{approved_resolved.name}'."
        )
    if resolved == approved_resolved:
        raise PreprocessingWriteError(
            f"{label} output path resolves to a directory rather than a file."
        )

    if resolved.exists():
        if _is_link_or_reparse_point(resolved) or not resolved.is_file():
            raise PreprocessingWriteError(
                f"Refusing to overwrite non-regular destination '{resolved.name}'."
            )
        if not recognized_checker(resolved):
            raise PreprocessingWriteError(
                f"Refusing to overwrite unrelated existing file '{resolved.name}'."
            )
        if not overwrite:
            raise FileExistsError(
                f"{label} output already exists and will not be overwritten silently: {resolved.name}"
            )
    return resolved


def resolve_safe_preprocessing_output_paths(
    preprocessed_pages_path: Path,
    preprocessing_manifest_path: Path,
    quality_report_path: Path,
    *,
    approved_output_dir: Path | None = None,
    raw_dir: Path | None = None,
    extracted_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path, Path]:
    """Validate and resolve all three M02-C preprocessing output destination paths safely."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    effective_approved = (
        workspace_resolved / DEFAULT_APPROVED_PREPROCESSED_DIR
        if approved_output_dir is None
        else Path(approved_output_dir)
    )
    effective_raw = (
        workspace_resolved / DEFAULT_RAW_DIR if raw_dir is None else Path(raw_dir)
    )
    effective_extracted = (
        workspace_resolved / DEFAULT_EXTRACTED_DIR
        if extracted_dir is None
        else Path(extracted_dir)
    )

    for dir_label, dpath in (
        ("Approved preprocessing output", effective_approved),
        ("Raw corpus", effective_raw),
        ("Extracted M02-B", effective_extracted),
    ):
        if _is_link_or_reparse_point(dpath):
            raise PreprocessingWriteError(
                f"{dir_label} directory '{dpath.name}' cannot be a link or reparse point."
            )

    approved_resolved = effective_approved.resolve(strict=False)
    raw_resolved = effective_raw.resolve(strict=False)
    extracted_resolved = effective_extracted.resolve(strict=False)

    if not approved_resolved.is_relative_to(workspace_resolved):
        raise PreprocessingWriteError(
            "Approved preprocessing output directory must reside inside the project workspace."
        )
    if approved_resolved.is_relative_to(raw_resolved) or raw_resolved.is_relative_to(approved_resolved):
        raise PreprocessingWriteError(
            "Approved preprocessing output directory cannot overlap with raw documents directory."
        )
    if approved_resolved.is_relative_to(extracted_resolved) or extracted_resolved.is_relative_to(
        approved_resolved
    ):
        raise PreprocessingWriteError(
            "Approved preprocessing output directory cannot overlap with immutable M02-B extracted directory."
        )

    res_pages = _resolve_single_output_target(
        preprocessed_pages_path,
        expected_suffix=".jsonl",
        approved_resolved=approved_resolved,
        raw_resolved=raw_resolved,
        m02b_extracted_resolved=extracted_resolved,
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_preprocessed_jsonl_file,
        label="Preprocessed pages JSONL",
    )
    res_manifest = _resolve_single_output_target(
        preprocessing_manifest_path,
        expected_suffix=".json",
        approved_resolved=approved_resolved,
        raw_resolved=raw_resolved,
        m02b_extracted_resolved=extracted_resolved,
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_preprocessing_manifest_file,
        label="Preprocessing manifest",
    )
    res_report = _resolve_single_output_target(
        quality_report_path,
        expected_suffix=".json",
        approved_resolved=approved_resolved,
        raw_resolved=raw_resolved,
        m02b_extracted_resolved=extracted_resolved,
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
        recognized_checker=_is_recognized_quality_report_file,
        label="Text quality report",
    )

    if len({res_pages, res_manifest, res_report}) != 3:
        raise PreprocessingWriteError("All three preprocessing output files must resolve to distinct paths.")

    return res_pages, res_manifest, res_report


def _aggregate_anomaly_summary(diagnostics: list[dict[str, Any]], phase: str) -> dict[str, dict[str, int]]:
    metrics: dict[str, dict[str, int]] = defaultdict(lambda: {"affected_pages": 0, "occurrences": 0})
    for diag in diagnostics:
        anom = diag[phase]

        def _rec(name: str, val: int) -> None:
            if val > 0:
                metrics[name]["affected_pages"] += 1
                metrics[name]["occurrences"] += val

        _rec("nbsp_u00a0", anom.get("nbsp_count", 0))
        _rec("exotic_unicode_spaces", sum(anom.get("exotic_space_counts", {}).values()))
        _rec("pua_configured_icons", sum(anom.get("pua_configured_icon_counts", {}).values()))
        _rec("pua_known_math_delimiters", sum(anom.get("pua_known_math_delimiter_counts", {}).values()))
        _rec("pua_unknown", sum(anom.get("pua_unknown_counts", {}).values()))
        _rec("unexpected_control_chars", sum(anom.get("unexpected_control_char_counts", {}).values()))
        _rec("replacement_chars_uFFFD", anom.get("replacement_char_count", 0))
        _rec("zero_width_chars", sum(anom.get("zero_width_char_counts", {}).values()))
        _rec("soft_hyphens_u00AD", anom.get("soft_hyphen_count", 0))
        _rec("hyphen_line_wrap_candidates", anom.get("hyphen_wrap_candidate_count", 0))
        _rec("web_anchor_markers", anom.get("web_anchor_marker_count", 0))
        _rec("greek_and_math_alpha", anom.get("greek_and_math_alpha_count", 0))
        _rec("math_operators_super_sub", anom.get("math_operator_super_sub_count", 0))
    return dict(sorted(metrics.items()))


def _detect_repeated_header_footer_candidates(
    diagnostics: list[dict[str, Any]],
) -> dict[str, Any]:
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for diag in diagnostics:
        by_doc[diag["document_id"]].append(diag)

    candidates: dict[str, Any] = {}
    for doc_id, items in sorted(by_doc.items()):
        top_counter: Counter[str] = Counter()
        bot_counter: Counter[str] = Counter()
        penult_counter: Counter[str] = Counter()
        for it in items:
            if it["first_line"]:
                top_counter[it["first_line"][:100]] += 1
            if it["last_line"]:
                bot_counter[it["last_line"][:100]] += 1
            if len(it["bottom_two_lines"]) >= 2:
                penult_counter[it["bottom_two_lines"][0][:100]] += 1
        doc_hits = {
            "repeated_top_lines": [
                {"line_prefix": k, "page_count": v}
                for k, v in top_counter.most_common(3)
                if v >= 3
            ],
            "repeated_last_lines": [
                {"line_prefix": k, "page_count": v}
                for k, v in bot_counter.most_common(3)
                if v >= 3
            ],
            "repeated_penultimate_lines": [
                {"line_prefix": k, "page_count": v}
                for k, v in penult_counter.most_common(3)
                if v >= 3
            ],
        }
        if any(doc_hits.values()):
            candidates[doc_id] = doc_hits
    return candidates


def preprocess_corpus(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    extracted_pages_path: Path = DEFAULT_EXTRACTED_PAGES_PATH,
    extraction_manifest_path: Path = DEFAULT_EXTRACTION_MANIFEST_PATH,
    document_manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH,
    baseline_path: Path | None = DEFAULT_BASELINE_PATH,
    preprocessed_pages_path: Path = DEFAULT_PREPROCESSED_PAGES_PATH,
    preprocessing_manifest_path: Path = DEFAULT_PREPROCESSING_MANIFEST_PATH,
    quality_report_path: Path = DEFAULT_QUALITY_REPORT_PATH,
    approved_output_dir: Path | None = None,
    raw_dir: Path | None = None,
    extracted_dir: Path | None = None,
    workspace_root: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run conservative, streaming M02-C preprocessing across verified M02-B extracted pages."""
    run_t0 = time.perf_counter()
    workspace_resolved = _resolve_workspace_root(workspace_root)

    cfg, cfg_sha256, resolved_cfg = load_and_validate_preprocessing_config(
        config_path, workspace_root=workspace_resolved
    )

    doc_manifest, doc_manifest_sha, resolved_doc_manifest = load_and_validate_document_manifest(
        document_manifest_path, workspace_root=workspace_resolved
    )
    if doc_manifest.get("corpus_preliminary_ready") is not True:
        raise PreprocessingError("Original M01 document_manifest.json is not preliminary-ready.")

    baseline_sha: str | None = None
    baseline_status: str | None = None
    if baseline_path is not None:
        resolved_baseline = _resolve_inside_workspace(
            baseline_path, workspace_resolved, label="Frozen corpus baseline"
        )
        baseline_sha = calculate_sha256(resolved_baseline, chunk_size=DEFAULT_CHUNK_SIZE)
        baseline_ver = verify_against_frozen_baseline(doc_manifest, resolved_baseline)
        baseline_status = baseline_ver.get("baseline_status")
        if not baseline_ver.get("benchmark_corpus_ready", False):
            raise PreprocessingError(
                f"Frozen corpus baseline verification failed: {baseline_ver.get('errors')}"
            )

    ext_ver = verify_extraction_artifacts(
        extracted_pages_path,
        extraction_manifest_path,
        document_manifest_path=resolved_doc_manifest,
        workspace_root=workspace_resolved,
    )
    if not ext_ver["verified"]:
        raise PreprocessingError(
            "Input M02-B extraction artifact verification failed: " + "; ".join(ext_ver["errors"])
        )

    resolved_ext_pages = _resolve_inside_workspace(
        extracted_pages_path, workspace_resolved, label="Extracted pages JSONL"
    )
    resolved_ext_manifest = _resolve_inside_workspace(
        extraction_manifest_path, workspace_resolved, label="Extraction manifest"
    )
    ext_manifest_sha = calculate_sha256(resolved_ext_manifest, chunk_size=DEFAULT_CHUNK_SIZE)
    ext_manifest = json.loads(resolved_ext_manifest.read_text(encoding="utf-8"))
    if not ext_manifest.get("ready_for_downstream_m02c", False):
        raise PreprocessingError("M02-B extraction_manifest.json reports ready_for_downstream_m02c=false.")

    effective_extracted_dir = (
        resolved_ext_pages.parent if extracted_dir is None else Path(extracted_dir)
    )
    res_pages, res_manifest, res_report = resolve_safe_preprocessing_output_paths(
        preprocessed_pages_path,
        preprocessing_manifest_path,
        quality_report_path,
        approved_output_dir=approved_output_dir,
        raw_dir=raw_dir,
        extracted_dir=effective_extracted_dir,
        workspace_root=workspace_resolved,
        overwrite=overwrite,
    )

    pages_preexisted = res_pages.exists()
    manifest_preexisted = res_manifest.exists()
    report_preexisted = res_report.exists()

    res_pages.parent.mkdir(parents=True, exist_ok=True)
    res_manifest.parent.mkdir(parents=True, exist_ok=True)
    res_report.parent.mkdir(parents=True, exist_ok=True)

    doc_meta_by_id = {d["document_id"]: d for d in doc_manifest["documents"]}
    ext_doc_by_id = {d["document_id"]: d for d in ext_manifest["documents"]}
    expected_page_count = int(ext_manifest["summary"]["total_page_records_written"])

    corpus_tracker = TransformationTracker()
    doc_stats: dict[str, dict[str, Any]] = {}
    for did, edoc in sorted(ext_doc_by_id.items()):
        doc_stats[did] = {
            "document_id": did,
            "filename": doc_meta_by_id.get(did, {}).get("filename", edoc["filename"]),
            "relative_path": doc_meta_by_id.get(did, {}).get("relative_path", edoc["relative_path"]),
            "source_sha256": edoc["source_sha256"],
            "expected_page_count": edoc["page_count"],
            "processed_page_count": 0,
            "successful_page_count": 0,
            "empty_page_count": 0,
            "failed_source_page_count": 0,
            "pages_with_warnings_count": 0,
            "original_character_count": 0,
            "cleaned_character_count": 0,
            "original_non_whitespace_character_count": 0,
            "cleaned_non_whitespace_character_count": 0,
            "original_word_count": 0,
            "cleaned_word_count": 0,
            "transformation_tracker": TransformationTracker(),
            "processing_duration_seconds": 0.0,
        }

    seen_page_ids: set[str] = set()
    diagnostics: list[dict[str, Any]] = []
    corpus_warnings: list[str] = []
    large_reduction_pages: list[dict[str, Any]] = []

    pages_succeeded = 0
    pages_empty = 0
    pages_failed_source = 0
    pages_with_warnings = 0

    orig_chars_total = 0
    clean_chars_total = 0
    orig_non_ws_total = 0
    clean_non_ws_total = 0
    orig_words_total = 0
    clean_words_total = 0

    jsonl_tmp_path: Path | None = None
    jsonl_hasher = hashlib.sha256()
    jsonl_size_bytes = 0
    pages_published_fresh = False
    report_published_fresh = False

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(res_pages.parent),
            prefix=f".{res_pages.stem}.",
            suffix=".tmp",
            delete=False,
        ) as out_handle:
            jsonl_tmp_path = Path(out_handle.name)

            with resolved_ext_pages.open("r", encoding="utf-8") as in_handle:
                for raw_line in in_handle:
                    stripped = raw_line.rstrip("\r\n")
                    if not stripped:
                        continue
                    src_record = json.loads(stripped)
                    did = src_record["document_id"]
                    pid = src_record["page_id"]
                    if pid in seen_page_ids:
                        raise PreprocessingError(f"Duplicate page_id encountered in input: {pid}")
                    if did not in doc_stats:
                        raise PreprocessingError(f"Input JSONL references unknown document_id: {did}")
                    seen_page_ids.add(pid)

                    out_record, diag = preprocess_page_record(
                        src_record,
                        cfg,
                        cfg_sha256,
                        doc_manifest_entry=doc_meta_by_id.get(did),
                        embedded_metadata=ext_doc_by_id[did].get("embedded_metadata"),
                    )
                    diagnostics.append(diag)

                    line_bytes = (json.dumps(out_record, ensure_ascii=False) + "\n").encode("utf-8")
                    out_handle.write(line_bytes)
                    jsonl_hasher.update(line_bytes)
                    jsonl_size_bytes += len(line_bytes)

                    dstat = doc_stats[did]
                    dstat["processed_page_count"] += 1
                    dstat["original_character_count"] += out_record["original_character_count"]
                    dstat["cleaned_character_count"] += out_record["cleaned_character_count"]
                    dstat["original_non_whitespace_character_count"] += out_record[
                        "original_non_whitespace_character_count"
                    ]
                    dstat["cleaned_non_whitespace_character_count"] += out_record[
                        "cleaned_non_whitespace_character_count"
                    ]
                    dstat["original_word_count"] += out_record["original_word_count"]
                    dstat["cleaned_word_count"] += out_record["cleaned_word_count"]
                    dstat["transformation_tracker"].merge(out_record["transformation_counts"])
                    dstat["processing_duration_seconds"] += diag["metrics"][
                        "preprocessing_duration_seconds"
                    ]

                    prep_st = out_record["preprocessing_status"]
                    if prep_st == PAGE_PREP_STATUS_FAILED_SOURCE:
                        pages_failed_source += 1
                        dstat["failed_source_page_count"] += 1
                    elif prep_st == PAGE_PREP_STATUS_EMPTY:
                        pages_empty += 1
                        dstat["empty_page_count"] += 1
                    else:
                        pages_succeeded += 1
                        dstat["successful_page_count"] += 1

                    if out_record["quality_warnings"]:
                        pages_with_warnings += 1
                        dstat["pages_with_warnings_count"] += 1
                        for w in out_record["quality_warnings"]:
                            corpus_warnings.append(f"[{pid}] {w}")

                    if diag["metrics"]["large_reduction_flagged"]:
                        large_reduction_pages.append(
                            {
                                "page_id": pid,
                                "original_chars": out_record["original_character_count"],
                                "cleaned_chars": out_record["cleaned_character_count"],
                                "reduction_ratio": out_record["text_length_reduction_ratio"],
                            }
                        )

                    orig_chars_total += out_record["original_character_count"]
                    clean_chars_total += out_record["cleaned_character_count"]
                    orig_non_ws_total += out_record["original_non_whitespace_character_count"]
                    clean_non_ws_total += out_record["cleaned_non_whitespace_character_count"]
                    orig_words_total += out_record["original_word_count"]
                    clean_words_total += out_record["cleaned_word_count"]
                    corpus_tracker.merge(out_record["transformation_counts"])

            out_handle.flush()
            os.fsync(out_handle.fileno())

        pages_output_sha = jsonl_hasher.hexdigest()
        total_elapsed = round(time.perf_counter() - run_t0, 6)

        document_summaries: list[dict[str, Any]] = []
        for did, dstat in sorted(doc_stats.items()):
            tr_dict = dstat["transformation_tracker"].to_dict()
            if dstat["processed_page_count"] != dstat["expected_page_count"] or dstat["failed_source_page_count"] > 0:
                doc_status = "PARTIALLY_PREPROCESSED"
            elif dstat["pages_with_warnings_count"] > 0:
                doc_status = "PREPROCESSED_WITH_WARNINGS"
            else:
                doc_status = "PREPROCESSED_OK"
            document_summaries.append(
                {
                    "document_id": did,
                    "filename": dstat["filename"],
                    "relative_path": dstat["relative_path"],
                    "source_sha256": dstat["source_sha256"],
                    "expected_page_count": dstat["expected_page_count"],
                    "processed_page_count": dstat["processed_page_count"],
                    "successful_page_count": dstat["successful_page_count"],
                    "empty_page_count": dstat["empty_page_count"],
                    "failed_source_page_count": dstat["failed_source_page_count"],
                    "pages_with_warnings_count": dstat["pages_with_warnings_count"],
                    "original_character_count": dstat["original_character_count"],
                    "cleaned_character_count": dstat["cleaned_character_count"],
                    "original_non_whitespace_character_count": dstat["original_non_whitespace_character_count"],
                    "cleaned_non_whitespace_character_count": dstat["cleaned_non_whitespace_character_count"],
                    "original_word_count": dstat["original_word_count"],
                    "cleaned_word_count": dstat["cleaned_word_count"],
                    "text_length_delta": dstat["cleaned_character_count"] - dstat["original_character_count"],
                    "transformation_counts": tr_dict,
                    "processing_duration_seconds": round(dstat["processing_duration_seconds"], 6),
                    "document_status": doc_status,
                }
            )

        processed_page_count = len(seen_page_ids)
        if processed_page_count == 0 or pages_failed_source == processed_page_count:
            run_status = CORPUS_PREP_STATUS_FAILED
            ready_m03 = False
        elif processed_page_count != expected_page_count or pages_failed_source > 0:
            run_status = CORPUS_PREP_STATUS_PARTIAL
            ready_m03 = False
        elif pages_with_warnings > 0 or corpus_warnings:
            run_status = CORPUS_PREP_STATUS_WITH_WARNINGS
            ready_m03 = True
        else:
            run_status = CORPUS_PREP_STATUS_OK
            ready_m03 = True

        ctrl_audit_samples: list[dict[str, str]] = []
        pua_math_pages: list[str] = []
        pua_unknown_pages: list[str] = []
        for diag in diagnostics:
            after = diag["after_anomalies"]
            if after["unexpected_control_char_contexts"]:
                for ctx in after["unexpected_control_char_contexts"]:
                    ctrl_audit_samples.append({"page_id": diag["page_id"], **ctx})
            if after["pua_known_math_delimiter_counts"]:
                pua_math_pages.append(diag["page_id"])
            if after["pua_unknown_counts"]:
                pua_unknown_pages.append(diag["page_id"])

        quality_report: dict[str, Any] = {
            "preprocessing_schema_version": PREPROCESSING_SCHEMA_VERSION,
            "preprocessing_config_version": cfg["preprocessing_config_version"],
            "preprocessing_config_sha256": cfg_sha256,
            "generated_at_utc": _utc_now_iso(),
            "preprocessing_duration_seconds": total_elapsed,
            "corpus_quality_metrics": {
                "document_count": len(document_summaries),
                "page_count": processed_page_count,
                "pages_with_quality_warnings_count": pages_with_warnings,
                "original_character_count": orig_chars_total,
                "cleaned_character_count": clean_chars_total,
                "original_non_whitespace_character_count": orig_non_ws_total,
                "cleaned_non_whitespace_character_count": clean_non_ws_total,
                "original_word_count": orig_words_total,
                "cleaned_word_count": clean_words_total,
                "text_length_delta": clean_chars_total - orig_chars_total,
                "text_length_reduction_ratio": (
                    round((orig_chars_total - clean_chars_total) / orig_chars_total, 6)
                    if orig_chars_total > 0 and clean_chars_total < orig_chars_total
                    else 0.0
                ),
                "empty_page_count": pages_empty,
                "failed_source_page_count": pages_failed_source,
            },
            "transformation_totals": corpus_tracker.to_dict(),
            "anomaly_comparison_before_after": {
                "before_preprocessing": _aggregate_anomaly_summary(diagnostics, "before_anomalies"),
                "after_preprocessing": _aggregate_anomaly_summary(diagnostics, "after_anomalies"),
            },
            "remaining_suspicious_character_audit": {
                "preserved_control_char_contexts": ctrl_audit_samples[:25],
                "preserved_math_pua_pages": pua_math_pages,
                "preserved_unknown_pua_pages": pua_unknown_pages,
                "large_text_reduction_flagged_pages": large_reduction_pages,
            },
            "repeated_header_footer_candidates_for_review": _detect_repeated_header_footer_candidates(
                diagnostics
            ),
            "unresolved_quality_warnings_count": len(corpus_warnings),
            "unresolved_quality_warnings": corpus_warnings,
            "documents": document_summaries,
        }

        os.replace(jsonl_tmp_path, res_pages)
        jsonl_tmp_path = None
        if not pages_preexisted:
            pages_published_fresh = True

        _atomic_write_json(quality_report, res_report)
        if not report_preexisted:
            report_published_fresh = True
        quality_report_sha = calculate_sha256(res_report, chunk_size=DEFAULT_CHUNK_SIZE)
        quality_report_size = res_report.stat().st_size

        preprocessing_manifest: dict[str, Any] = {
            "preprocessing_schema_version": PREPROCESSING_SCHEMA_VERSION,
            "preprocessing_config_version": cfg["preprocessing_config_version"],
            "preprocessing_config_relative_path": _safe_workspace_relative_posix(
                resolved_cfg, workspace_resolved
            ),
            "preprocessing_config_sha256": cfg_sha256,
            "generated_at_utc": _utc_now_iso(),
            "preprocessing_duration_seconds": total_elapsed,
            "inputs": {
                "frozen_corpus_baseline_sha256": baseline_sha,
                "frozen_baseline_status": baseline_status,
                "document_manifest_relative_path": _safe_workspace_relative_posix(
                    resolved_doc_manifest, workspace_resolved
                ),
                "document_manifest_sha256": doc_manifest_sha,
                "extraction_manifest_relative_path": _safe_workspace_relative_posix(
                    resolved_ext_manifest, workspace_resolved
                ),
                "extraction_manifest_sha256": ext_manifest_sha,
                "extracted_pages_relative_path": _safe_workspace_relative_posix(
                    resolved_ext_pages, workspace_resolved
                ),
                "extracted_pages_sha256": ext_ver["pages_jsonl_sha256"],
            },
            "operation_order": cfg["operation_order"],
            "expected_counts": {
                "document_count": len(doc_manifest["documents"]),
                "page_count": expected_page_count,
            },
            "processed_counts": {
                "document_count": len(document_summaries),
                "page_count": processed_page_count,
                "successful_page_count": pages_succeeded,
                "empty_page_count": pages_empty,
                "failed_source_page_count": pages_failed_source,
                "pages_with_quality_warnings_count": pages_with_warnings,
                "unique_page_id_count": len(seen_page_ids),
            },
            "before_after_statistics": quality_report["corpus_quality_metrics"],
            "transformation_totals": corpus_tracker.to_dict(),
            "outputs": {
                "preprocessed_pages_jsonl": {
                    "relative_path": _safe_workspace_relative_posix(res_pages, workspace_resolved),
                    "size_bytes": jsonl_size_bytes,
                    "sha256": pages_output_sha,
                    "record_count": processed_page_count,
                    "encoding": "utf-8",
                },
                "text_quality_report_json": {
                    "relative_path": _safe_workspace_relative_posix(res_report, workspace_resolved),
                    "size_bytes": quality_report_size,
                    "sha256": quality_report_sha,
                    "encoding": "utf-8",
                },
                "preprocessing_manifest_json": {
                    "relative_path": _safe_workspace_relative_posix(res_manifest, workspace_resolved),
                    "encoding": "utf-8",
                },
            },
            "preprocessing_run_status": run_status,
            "ready_for_downstream_m03": ready_m03,
            "unresolved_quality_warnings_count": len(corpus_warnings),
            "known_limitations": [
                "No OCR performed; image-only pages are preserved with empty status warnings.",
                "Mathematical formulas, flattened PDF tables, and custom LaTeX PUA bracket glyphs remain unparsed linear text.",
                "Unverified table control symbols (such as U+0013 and U+0017) are preserved and flagged rather than guessed.",
                "Line-wrap hyphenations and repeated headers/footers are reported for review rather than aggressively removed.",
                "Automated character reduction and word counts do not measure downstream RAG retrieval accuracy.",
            ],
            "documents": document_summaries,
        }

        _atomic_write_json(preprocessing_manifest, res_manifest)
    except OSError as exc:
        if pages_published_fresh and res_pages.exists():
            res_pages.unlink(missing_ok=True)
        if report_published_fresh and res_report.exists():
            res_report.unlink(missing_ok=True)
        raise PreprocessingWriteError(
            f"Failed to publish preprocessing artifacts safely ({type(exc).__name__}): {exc}"
        ) from exc
    except Exception:
        if pages_published_fresh and res_pages.exists():
            res_pages.unlink(missing_ok=True)
        if report_published_fresh and res_report.exists():
            res_report.unlink(missing_ok=True)
        raise
    finally:
        if jsonl_tmp_path is not None and jsonl_tmp_path.exists():
            jsonl_tmp_path.unlink(missing_ok=True)
        if not manifest_preexisted and not res_manifest.exists():
            if pages_published_fresh and res_pages.exists():
                res_pages.unlink(missing_ok=True)
            if report_published_fresh and res_report.exists():
                res_report.unlink(missing_ok=True)

    verification = verify_preprocessing_artifacts(
        res_pages,
        res_manifest,
        res_report,
        config_path=resolved_cfg,
        extracted_pages_path=resolved_ext_pages,
        extraction_manifest_path=resolved_ext_manifest,
        document_manifest_path=resolved_doc_manifest,
        workspace_root=workspace_resolved,
    )
    if not verification["verified"]:
        raise PreprocessingError(
            "Post-write verification of preprocessing artifacts failed: "
            + "; ".join(verification["errors"])
        )

    return {
        "preprocessing_manifest": preprocessing_manifest,
        "text_quality_report": quality_report,
        "artifact_verification": verification,
        "preprocessed_pages_path": res_pages,
        "preprocessing_manifest_path": res_manifest,
        "quality_report_path": res_report,
    }


def verify_preprocessing_artifacts(
    preprocessed_pages_path: Path,
    preprocessing_manifest_path: Path,
    quality_report_path: Path,
    *,
    config_path: Path | None = None,
    extracted_pages_path: Path | None = None,
    extraction_manifest_path: Path | None = None,
    document_manifest_path: Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Verify integrity, freshness, provenance completeness, and offset mappings of M02-C outputs."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        workspace_resolved = _resolve_workspace_root(workspace_root)
        res_pages = _resolve_inside_workspace(
            preprocessed_pages_path, workspace_resolved, label="Preprocessed pages JSONL"
        )
        res_manifest = _resolve_inside_workspace(
            preprocessing_manifest_path, workspace_resolved, label="Preprocessing manifest"
        )
        res_report = _resolve_inside_workspace(
            quality_report_path, workspace_resolved, label="Text quality report"
        )
    except PathSecurityError as exc:
        return {
            "verification_status": PREPROCESSING_ARTIFACT_NOT_READY,
            "verified": False,
            "preprocessed_pages_sha256": None,
            "preprocessed_pages_record_count": 0,
            "unique_page_ids": 0,
            "errors": [str(exc)],
            "warnings": [],
        }

    for lbl, fpath in (
        ("Preprocessing manifest", res_manifest),
        ("Preprocessed pages JSONL", res_pages),
        ("Text quality report", res_report),
    ):
        if _is_link_or_reparse_point(fpath) or not fpath.is_file():
            errors.append(f"{lbl} missing or not a regular file: {fpath.name}")

    if errors:
        return {
            "verification_status": PREPROCESSING_ARTIFACT_NOT_READY,
            "verified": False,
            "preprocessed_pages_sha256": None,
            "preprocessed_pages_record_count": 0,
            "unique_page_ids": 0,
            "errors": errors,
            "warnings": warnings,
        }

    try:
        manifest = json.loads(res_manifest.read_text(encoding="utf-8"))
        report = json.loads(res_report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {
            "verification_status": PREPROCESSING_ARTIFACT_NOT_READY,
            "verified": False,
            "preprocessed_pages_sha256": None,
            "preprocessed_pages_record_count": 0,
            "unique_page_ids": 0,
            "errors": [f"Unable to read preprocessing JSON artifact ({type(exc).__name__})."],
            "warnings": warnings,
        }

    if not isinstance(manifest, dict) or manifest.get("preprocessing_schema_version") != PREPROCESSING_SCHEMA_VERSION:
        errors.append("Preprocessing manifest schema_version is missing or unsupported.")
    if not isinstance(report, dict) or report.get("preprocessing_schema_version") != PREPROCESSING_SCHEMA_VERSION:
        errors.append("Text quality report schema_version is missing or unsupported.")

    inputs_meta = manifest.get("inputs", {})
    if config_path is not None:
        try:
            r_cfg = _resolve_inside_workspace(config_path, workspace_resolved, label="Preprocessing config")
            if calculate_sha256(r_cfg, chunk_size=DEFAULT_CHUNK_SIZE) != manifest.get("preprocessing_config_sha256"):
                errors.append("Preprocessing config SHA-256 mismatch (artifacts are stale relative to config).")
        except (PathSecurityError, OSError) as exc:
            errors.append(f"Unable to verify config freshness ({type(exc).__name__}).")

    if extraction_manifest_path is not None:
        try:
            r_em = _resolve_inside_workspace(extraction_manifest_path, workspace_resolved, label="Extraction manifest")
            if calculate_sha256(r_em, chunk_size=DEFAULT_CHUNK_SIZE) != inputs_meta.get("extraction_manifest_sha256"):
                errors.append("M02-B extraction_manifest.json SHA-256 mismatch (preprocessing artifacts are stale).")
        except (PathSecurityError, OSError) as exc:
            errors.append(f"Unable to verify extraction manifest freshness ({type(exc).__name__}).")

    if document_manifest_path is not None:
        try:
            r_dm = _resolve_inside_workspace(document_manifest_path, workspace_resolved, label="Document manifest")
            if calculate_sha256(r_dm, chunk_size=DEFAULT_CHUNK_SIZE) != inputs_meta.get("document_manifest_sha256"):
                errors.append("M01 document_manifest.json SHA-256 mismatch (preprocessing artifacts are stale).")
        except (PathSecurityError, OSError) as exc:
            errors.append(f"Unable to verify document manifest freshness ({type(exc).__name__}).")

    expected_input_page_hashes: dict[str, str | None] | None = None
    if extracted_pages_path is not None:
        try:
            r_ep = _resolve_inside_workspace(extracted_pages_path, workspace_resolved, label="Extracted pages JSONL")
            if calculate_sha256(r_ep, chunk_size=DEFAULT_CHUNK_SIZE) != inputs_meta.get("extracted_pages_sha256"):
                errors.append("M02-B extracted_pages.jsonl SHA-256 mismatch (preprocessing artifacts are stale).")
            expected_input_page_hashes = {}
            with r_ep.open("r", encoding="utf-8") as ep_handle:
                for ln in ep_handle:
                    s = ln.strip()
                    if s:
                        rec = json.loads(s)
                        expected_input_page_hashes[rec["page_id"]] = rec.get("text_sha256")
        except (PathSecurityError, OSError, json.JSONDecodeError, KeyError) as exc:
            errors.append(f"Unable to inspect M02-B extracted_pages.jsonl ({type(exc).__name__}).")

    outputs_meta = manifest.get("outputs", {})
    pages_out = outputs_meta.get("preprocessed_pages_jsonl", {})
    report_out = outputs_meta.get("text_quality_report_json", {})

    actual_pages_sha: str | None = None
    try:
        actual_pages_size = res_pages.stat().st_size
        actual_pages_sha = calculate_sha256(res_pages, chunk_size=DEFAULT_CHUNK_SIZE)
        actual_report_size = res_report.stat().st_size
        actual_report_sha = calculate_sha256(res_report, chunk_size=DEFAULT_CHUNK_SIZE)
    except OSError as exc:
        errors.append(f"Unable to stat or hash preprocessing outputs ({type(exc).__name__}): {exc}")
        return {
            "verification_status": PREPROCESSING_ARTIFACT_NOT_READY,
            "verified": False,
            "preprocessed_pages_sha256": actual_pages_sha,
            "preprocessed_pages_record_count": 0,
            "unique_page_ids": 0,
            "errors": errors,
            "warnings": warnings,
        }

    if actual_pages_size != pages_out.get("size_bytes"):
        errors.append(
            f"Preprocessed JSONL size mismatch: manifest={pages_out.get('size_bytes')}, actual={actual_pages_size}."
        )
    if actual_pages_sha != pages_out.get("sha256"):
        errors.append(
            f"Preprocessed JSONL SHA-256 mismatch: manifest={pages_out.get('sha256')}, actual={actual_pages_sha}."
        )
    if actual_report_size != report_out.get("size_bytes") or actual_report_sha != report_out.get("sha256"):
        errors.append("Text quality report size or SHA-256 mismatch vs preprocessing_manifest.json.")

    seen_ids: set[str] = set()
    record_count = 0
    total_clean_chars = 0
    total_clean_words = 0

    try:
        with res_pages.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.rstrip("\r\n")
                if not stripped:
                    errors.append(f"Unexpected blank line in preprocessed JSONL at line {line_num}.")
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    errors.append(f"Corrupt JSON line {line_num}: {exc}")
                    continue

                record_count += 1
                pid = rec.get("page_id")
                if not isinstance(pid, str) or not pid:
                    errors.append(f"Line {line_num} missing valid page_id.")
                elif pid in seen_ids:
                    errors.append(f"Duplicate page_id '{pid}' in preprocessed JSONL.")
                else:
                    seen_ids.add(pid)

                ctext = rec.get("cleaned_text")
                if not isinstance(ctext, str):
                    errors.append(f"Line {line_num} cleaned_text must be a string.")
                    continue

                expected_csha = hashlib.sha256(ctext.encode("utf-8")).hexdigest()
                if rec.get("cleaned_text_sha256") != expected_csha:
                    errors.append(f"Line {line_num} cleaned_text_sha256 mismatch.")
                if rec.get("cleaned_character_count") != len(ctext):
                    errors.append(f"Line {line_num} cleaned_character_count mismatch.")
                if rec.get("cleaned_word_count") != len(ctext.split()):
                    errors.append(f"Line {line_num} cleaned_word_count mismatch.")
                if rec.get("preprocessing_status") not in VALID_PAGE_PREP_STATUSES:
                    errors.append(f"Line {line_num} invalid preprocessing_status.")

                orig_len = rec.get("original_character_count")
                if not _is_non_bool_int(orig_len) or orig_len < 0:
                    errors.append(f"Line {line_num} invalid original_character_count.")
                else:
                    map_errs = validate_offset_mapping(rec.get("span_mapping"), orig_len, len(ctext))
                    if map_errs:
                        errors.append(f"Line {line_num} ({pid}) invalid span_mapping: {map_errs[0]}")

                if expected_input_page_hashes is not None and isinstance(pid, str):
                    if pid not in expected_input_page_hashes:
                        errors.append(f"Line {line_num} page_id '{pid}' not found in source extracted_pages.jsonl.")
                    elif rec.get("original_text_sha256") != expected_input_page_hashes[pid]:
                        errors.append(f"Line {line_num} original_text_sha256 mismatch for '{pid}'.")

                total_clean_chars += len(ctext)
                total_clean_words += len(ctext.split())
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"Unable to read preprocessed JSONL ({type(exc).__name__}): {exc}")

    if record_count != pages_out.get("record_count"):
        errors.append(
            f"Record count mismatch: manifest={pages_out.get('record_count')}, actual={record_count}."
        )

    if expected_input_page_hashes is not None:
        missing = sorted(set(expected_input_page_hashes.keys()) - seen_ids)
        if missing:
            errors.append(f"Missing {len(missing)} page_id(s) from source extracted_pages.jsonl (e.g. {missing[0]}).")

    stats = manifest.get("before_after_statistics", {})
    if stats.get("cleaned_character_count") != total_clean_chars:
        errors.append(
            f"Aggregate cleaned_character_count mismatch: manifest={stats.get('cleaned_character_count')}, jsonl={total_clean_chars}."
        )
    if stats.get("cleaned_word_count") != total_clean_words:
        errors.append(
            f"Aggregate cleaned_word_count mismatch: manifest={stats.get('cleaned_word_count')}, jsonl={total_clean_words}."
        )

    verified = len(errors) == 0
    return {
        "verification_status": PREPROCESSING_ARTIFACT_VERIFIED if verified else PREPROCESSING_ARTIFACT_NOT_READY,
        "verified": verified,
        "preprocessed_pages_sha256": actual_pages_sha,
        "preprocessed_pages_record_count": record_count,
        "unique_page_ids": len(seen_ids),
        "errors": errors,
        "warnings": warnings,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.preprocessing.text_preprocessor",
        description="Run conservative, evidence-preserving text preprocessing over M02-B extracted pages.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--extracted-pages", type=Path, default=DEFAULT_EXTRACTED_PAGES_PATH)
    parser.add_argument("--extraction-manifest", type=Path, default=DEFAULT_EXTRACTION_MANIFEST_PATH)
    parser.add_argument("--document-manifest", type=Path, default=DEFAULT_DOCUMENT_MANIFEST_PATH)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--pages-output", type=Path, default=DEFAULT_PREPROCESSED_PAGES_PATH)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_PREPROCESSING_MANIFEST_PATH)
    parser.add_argument("--quality-report-output", type=Path, default=DEFAULT_QUALITY_REPORT_PATH)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--extracted-dir", type=Path, default=None)
    parser.add_argument("--workspace-root", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for M02-C preprocessing execution and verification."""
    _configure_utf8_streams()
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_only:
        ver = verify_preprocessing_artifacts(
            args.pages_output,
            args.manifest_output,
            args.quality_report_output,
            config_path=args.config,
            extracted_pages_path=args.extracted_pages,
            extraction_manifest_path=args.extraction_manifest,
            document_manifest_path=args.document_manifest,
            workspace_root=args.workspace_root,
        )
        print(json.dumps(ver, indent=2, ensure_ascii=False))
        return 0 if ver["verified"] else 1

    try:
        result = preprocess_corpus(
            config_path=args.config,
            extracted_pages_path=args.extracted_pages,
            extraction_manifest_path=args.extraction_manifest,
            document_manifest_path=args.document_manifest,
            baseline_path=None if args.no_baseline else args.baseline,
            preprocessed_pages_path=args.pages_output,
            preprocessing_manifest_path=args.manifest_output,
            quality_report_path=args.quality_report_output,
            approved_output_dir=args.output_dir,
            raw_dir=args.raw_dir,
            extracted_dir=args.extracted_dir,
            workspace_root=args.workspace_root,
            overwrite=args.overwrite,
        )
    except (
        PreprocessingConfigError,
        PreprocessingError,
        PreprocessingWriteError,
        PathSecurityError,
        FileExistsError,
        ValueError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    manifest = result["preprocessing_manifest"]
    ver = result["artifact_verification"]
    print(
        json.dumps(
            {
                "preprocessing_run_status": manifest["preprocessing_run_status"],
                "ready_for_downstream_m03": manifest["ready_for_downstream_m03"],
                "artifact_verification_status": ver["verification_status"],
                "processed_counts": manifest["processed_counts"],
                "before_after_statistics": manifest["before_after_statistics"],
                "transformation_totals": manifest["transformation_totals"],
                "outputs": manifest["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if manifest["ready_for_downstream_m03"] and ver["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
