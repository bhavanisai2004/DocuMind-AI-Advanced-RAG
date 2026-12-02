"""Pure standard-library fixed-size and overlapping chunking primitives (M03-A)."""

from __future__ import annotations

from typing import Any

from app.chunking.chunk_contracts import (
    ChunkingConfigError,
    ChunkingError,
    build_chunk_record,
    validate_single_chunk_configuration,
)
from app.preprocessing.text_preprocessor import validate_offset_mapping


def chunk_text_window_ranges(
    text_length: int,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """Compute half-open ``[start, end)`` slice ranges inside a single page.

    Rules:
    - Returns ``[]`` for ``text_length == 0`` (handled explicitly as an empty source page).
    - Starts at offset ``0`` and steps by ``step_size = chunk_size - chunk_overlap``.
    - Stops immediately once ``end == text_length``, preventing redundant trailing chunks
      that would fall completely inside the preceding window.
    """
    if isinstance(text_length, bool) or not isinstance(text_length, int) or text_length < 0:
        raise ValueError(f"text_length must be a non-negative integer, got {text_length!r}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ChunkingConfigError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ChunkingConfigError(
            f"chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size "
            f"(got chunk_overlap={chunk_overlap!r}, chunk_size={chunk_size!r})."
        )

    if text_length == 0:
        return []

    step = chunk_size - chunk_overlap
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < text_length:
        end = min(start + chunk_size, text_length)
        ranges.append((start, end))
        if end >= text_length:
            break
        start += step
    return ranges


def compute_page_interval_coverage(
    intervals: list[tuple[int, int]],
    page_length: int,
) -> dict[str, int]:
    """Compute exact covered and overlap-duplicated characters via per-page interval union."""
    if page_length == 0:
        return {
            "source_characters": 0,
            "emitted_chunk_characters": 0,
            "unique_covered_characters": 0,
            "repeated_characters": 0,
            "uncovered_characters": 0,
        }
    if not intervals:
        return {
            "source_characters": page_length,
            "emitted_chunk_characters": 0,
            "unique_covered_characters": 0,
            "repeated_characters": 0,
            "uncovered_characters": page_length,
        }

    sorted_iv = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[list[int]] = []
    emitted_sum = 0
    for s, e in sorted_iv:
        if s < 0 or e <= s or e > page_length:
            raise ChunkingError(
                f"Invalid chunk interval [{s}, {e}) for page_length={page_length}."
            )
        emitted_sum += e - s
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        elif e > merged[-1][1]:
            merged[-1][1] = e

    unique_covered = sum(e - s for s, e in merged)
    return {
        "source_characters": page_length,
        "emitted_chunk_characters": emitted_sum,
        "unique_covered_characters": unique_covered,
        "repeated_characters": emitted_sum - unique_covered,
        "uncovered_characters": page_length - unique_covered,
    }


def reconstruct_page_from_chunks(
    page_chunks: list[dict[str, Any]],
    expected_cleaned_text: str,
) -> list[str]:
    """Reconstruct cleaned page text from chunk slices and verify non-overlap or overlap consistency.

    - For non-overlapping strategies (``chunk_overlap == 0``), sequential concatenation
      must reproduce ``expected_cleaned_text`` identically.
    - For overlapping strategies (``chunk_overlap > 0``), every overlapping slice between
      consecutive chunks must agree character-for-character and offset placement must
      reconstruct ``expected_cleaned_text`` completely without gaps.
    """
    errors: list[str] = []
    n = len(expected_cleaned_text)
    if n == 0:
        if page_chunks:
            errors.append(f"Empty page unexpectedly produced {len(page_chunks)} chunk(s).")
        return errors

    if not page_chunks:
        return [f"Nonempty page (length={n}) produced 0 chunks."]

    ordered = sorted(page_chunks, key=lambda c: int(c["chunk_index_within_page"]))
    overlap_cfg = int(ordered[0]["chunk_overlap"])

    if overlap_cfg == 0:
        joined = "".join(c["chunk_text"] for c in ordered)
        if joined != expected_cleaned_text:
            errors.append(
                f"Sequential chunk concatenation failed to reconstruct cleaned page {ordered[0]['page_id']}."
            )

    buffer: list[str | None] = [None] * n
    prev_end = 0
    prev_text = ""
    for expected_idx, ch in enumerate(ordered):
        idx = int(ch["chunk_index_within_page"])
        if idx != expected_idx:
            errors.append(
                f"Non-contiguous chunk_index_within_page on {ch['page_id']}: expected {expected_idx}, got {idx}."
            )
            return errors
        cs = int(ch["cleaned_start_offset"])
        ce = int(ch["cleaned_end_offset"])
        txt = str(ch["chunk_text"])
        if cs < 0 or ce <= cs or ce > n or len(txt) != (ce - cs):
            errors.append(f"Invalid slice [{cs}, {ce}) on chunk {ch['chunk_id']}.")
            return errors
        if txt != expected_cleaned_text[cs:ce]:
            errors.append(f"Chunk text mismatch vs cleaned_text[{cs}:{ce}] on {ch['chunk_id']}.")
            return errors

        if expected_idx == 0 and cs != 0:
            errors.append(f"First chunk on {ch['page_id']} did not start at offset 0 (started at {cs}).")
        elif expected_idx > 0:
            if cs > prev_end:
                errors.append(
                    f"Uncovered gap detected between chunks on {ch['page_id']} at index {expected_idx}: "
                    f"prev_end={prev_end}, start={cs}."
                )
            if ce <= prev_end:
                errors.append(
                    f"Redundant non-advancing chunk detected on {ch['page_id']} at index {expected_idx}."
                )
            if overlap_cfg > 0 and cs < prev_end:
                shared_len = prev_end - cs
                if shared_len > ce - cs:
                    errors.append(f"Redundant subset chunk detected on {ch['chunk_id']}.")
                if prev_text[-shared_len:] != txt[:shared_len]:
                    errors.append(
                        f"Overlap slice mismatch between consecutive chunks on {ch['page_id']} at index {expected_idx}."
                    )
            elif overlap_cfg == 0 and cs != prev_end:
                errors.append(
                    f"Non-contiguous fixed boundary on {ch['page_id']}: expected start={prev_end}, got {cs}."
                )

        for pos, char in enumerate(txt, start=cs):
            existing = buffer[pos]
            if existing is not None and existing != char:
                errors.append(
                    f"Reconstructed overlap conflict at offset {pos} on {ch['page_id']}."
                )
                return errors
            buffer[pos] = char

        prev_end = ce
        prev_text = txt

    if any(cell is None for cell in buffer):
        errors.append(f"Incomplete page reconstruction on {ordered[0]['page_id']} (uncovered gap detected).")
    elif "".join(cell for cell in buffer if cell is not None) != expected_cleaned_text:
        errors.append(f"Reconstructed buffer does not equal expected cleaned_text on {ordered[0]['page_id']}.")

    return errors


def count_boundary_splits(
    cleaned_text: str,
    ranges: list[tuple[int, int]],
) -> dict[str, int]:
    """Count internal non-final boundary cuts that fall mid-word or without terminal sentence punctuation.

    This is a purely structural signal describing split positions, not a measure of retrieval accuracy.
    """
    n = len(cleaned_text)
    if len(ranges) <= 1 or n == 0:
        return {
            "internal_boundary_count": 0,
            "potential_sentence_boundary_splits": 0,
            "mid_word_boundary_splits": 0,
        }

    terminal_chars = frozenset({".", "!", "?", "…", "。", "！", "？"})
    closer_chars = frozenset({'"', "'", ")", "]", "}", "”", "’", "»"})

    potential_sentence_splits = 0
    mid_word_splits = 0
    internal_boundaries = len(ranges) - 1

    for _start, end in ranges[:-1]:
        if end <= 0 or end >= n:
            continue
        left_char = cleaned_text[end - 1]
        right_char = cleaned_text[end]
        is_mid_word = (not left_char.isspace()) and (not right_char.isspace())
        if is_mid_word:
            mid_word_splits += 1

        trimmed_prefix = cleaned_text[:end].rstrip()
        ends_sentence = False
        if trimmed_prefix:
            idx = len(trimmed_prefix) - 1
            while idx >= 0 and trimmed_prefix[idx] in closer_chars:
                idx -= 1
            if idx >= 0 and trimmed_prefix[idx] in terminal_chars:
                ends_sentence = True
        if is_mid_word or not ends_sentence:
            potential_sentence_splits += 1

    return {
        "internal_boundary_count": internal_boundaries,
        "potential_sentence_boundary_splits": potential_sentence_splits,
        "mid_word_boundary_splits": mid_word_splits,
    }


def chunk_preprocessed_page_record(
    page_record: dict[str, Any],
    chunk_config: dict[str, Any],
    *,
    chunk_config_file_sha256: str,
    schema_version: str,
    config_version: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chunk one validated M02-C preprocessed page record cleanly within page boundaries."""
    validated_cfg = validate_single_chunk_configuration(
        chunk_config, schema_version=schema_version
    )
    cleaned_text = page_record["cleaned_text"]
    page_len = len(cleaned_text)

    if len(cleaned_text) != int(page_record["cleaned_character_count"]):
        raise ChunkingError(
            f"Preprocessed page {page_record.get('page_id')} cleaned_character_count mismatch."
        )

    smap = page_record.get("span_mapping")
    if not isinstance(smap, dict):
        raise ChunkingError(f"Preprocessed page {page_record.get('page_id')} is missing span_mapping.")
    map_errors = validate_offset_mapping(
        smap,
        orig_len=int(page_record["original_character_count"]),
        clean_len=page_len,
    )
    if map_errors:
        raise ChunkingError(
            f"Upstream span_mapping invalid on {page_record.get('page_id')}: {map_errors[0]}"
        )

    ranges = chunk_text_window_ranges(
        page_len,
        chunk_size=validated_cfg["chunk_size"],
        chunk_overlap=validated_cfg["chunk_overlap"],
    )

    chunks: list[dict[str, Any]] = []
    total_chunks = len(ranges)
    for idx, (cs, ce) in enumerate(ranges):
        slice_text = cleaned_text[cs:ce]
        record = build_chunk_record(
            page_record=page_record,
            chunk_config=validated_cfg,
            chunk_config_file_sha256=chunk_config_file_sha256,
            chunk_index_within_page=idx,
            total_chunks_in_page=total_chunks,
            cleaned_start_offset=cs,
            cleaned_end_offset=ce,
            chunk_text=slice_text,
            schema_version=schema_version,
            config_version=config_version,
        )
        chunks.append(record)

    cov = compute_page_interval_coverage(ranges, page_len)
    splits = count_boundary_splits(cleaned_text, ranges)
    page_diag = {
        "document_id": page_record["document_id"],
        "page_id": page_record["page_id"],
        "page_number": int(page_record["page_number"]),
        "is_empty_source_page": page_len == 0,
        "is_whitespace_only_source_page": page_len > 0 and not cleaned_text.strip(),
        "chunk_count": total_chunks,
        "coverage": cov,
        "boundary_splits": splits,
        "quality_warnings": list(page_record.get("quality_warnings", [])),
    }
    return chunks, page_diag
