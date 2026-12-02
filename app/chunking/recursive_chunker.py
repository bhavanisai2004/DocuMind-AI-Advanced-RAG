"""Pure standard-library, boundary-aware recursive text chunking primitives (M03-B)."""

from __future__ import annotations

import re
from typing import Any

from app.chunking.chunk_contracts import (
    CANONICAL_RECURSIVE_SEPARATORS,
    STRATEGY_RECURSIVE,
    ChunkingConfigError,
    ChunkingError,
    build_chunk_record,
    validate_single_chunk_configuration,
)
from app.chunking.fixed_size_chunker import (
    compute_page_interval_coverage,
    count_boundary_splits,
)
from app.preprocessing.text_preprocessor import validate_offset_mapping

_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}[ \t]*")
_LINE_SPLIT_RE = re.compile(r"\n")
_SENTENCE_CANDIDATE_RE = re.compile(r"([.!?…])([)\]'\"”’»]*)\s+")
_WORD_SPLIT_RE = re.compile(r"\s+")

_ABBREVIATION_PREFIXES = frozenset(
    {
        "al",
        "approx",
        "art",
        "cf",
        "ch",
        "dept",
        "dr",
        "eg",
        "eq",
        "eqs",
        "est",
        "etc",
        "fig",
        "figs",
        "inc",
        "ie",
        "ltd",
        "mr",
        "mrs",
        "ms",
        "no",
        "nos",
        "pp",
        "prof",
        "ref",
        "refs",
        "sec",
        "secs",
        "tab",
        "tabs",
        "univ",
        "vol",
        "vols",
        "vs",
    }
)


def _is_false_sentence_period(text: str, start: int, punct_pos: int) -> bool:
    """Heuristically reject common abbreviations and single-letter initials before '.'."""
    # Extract alphanumeric + dotted stem immediately preceding punct_pos inside [start, punct_pos].
    cursor = punct_pos - 1
    while cursor >= start and (text[cursor].isalnum() or text[cursor] == "."):
        cursor -= 1
    token = text[cursor + 1 : punct_pos + 1]
    if not token:
        return True

    stripped_token = token.rstrip(".").lower().replace(".", "")
    if stripped_token in _ABBREVIATION_PREFIXES:
        return True

    # Single ASCII letter initial (e.g., "A. Vaswani", "J. Smith", "U.S.")
    prefix_before_dot = token[:-1]
    if len(prefix_before_dot) == 1 and prefix_before_dot.isalpha():
        return True
    if "." in prefix_before_dot and all(len(part) <= 2 for part in prefix_before_dot.split(".") if part):
        return True
    return False


def find_separator_cuts(
    text: str,
    start: int,
    end: int,
    separator_name: str,
) -> list[int]:
    """Return sorted interior cut positions ``start < cut < end`` preserving separators on left."""
    cuts: list[int] = []
    if separator_name == "paragraph_boundary":
        for match in _PARAGRAPH_SPLIT_RE.finditer(text, start, end):
            cut = match.end()
            if start < cut < end:
                cuts.append(cut)
    elif separator_name == "line_boundary":
        for match in _LINE_SPLIT_RE.finditer(text, start, end):
            cut = match.end()
            if start < cut < end:
                cuts.append(cut)
    elif separator_name == "sentence_boundary":
        for match in _SENTENCE_CANDIDATE_RE.finditer(text, start, end):
            punct = match.group(1)
            punct_pos = match.start(1)
            if punct == "." and _is_false_sentence_period(text, start, punct_pos):
                continue
            cut = match.end()
            if start < cut < end:
                cuts.append(cut)
    elif separator_name == "word_whitespace_boundary":
        for match in _WORD_SPLIT_RE.finditer(text, start, end):
            cut = match.end()
            if start < cut < end:
                cuts.append(cut)
    else:
        raise ChunkingConfigError(f"Unknown recursive separator level: {separator_name!r}.")
    return cuts


def recursive_split_interval(
    text: str,
    start: int,
    end: int,
    *,
    chunk_size: int,
    min_level_idx: int = 0,
    boundary_label: str = "page_end",
    split_stats: dict[str, int] | None = None,
) -> list[tuple[int, int, str]]:
    """Recursively decompose ``text[start:end]`` into contiguous leaf units of length ``<= chunk_size``.

    Base case:
      - ``end <= start`` -> ``[]``
      - ``(end - start) <= chunk_size`` -> ``[(start, end, boundary_label)]``
    Recursive case:
      - Tries separator levels in precedence order from ``min_level_idx`` through level 4
        (``word_whitespace_boundary``). The first level yielding interior cuts partitions the interval
        into strictly shorter child spans and recurses from ``level_idx + 1``.
      - If no separator matches inside an oversized token, level 5 (``character_fallback``)
        deterministically slices it into ``<= chunk_size`` spans so progress and max length hold.
    """
    if end <= start:
        return []

    span_len = end - start
    if span_len <= chunk_size:
        return [(start, end, boundary_label)]

    # Scan levels 1..4 (indices 0..3 of CANONICAL_RECURSIVE_SEPARATORS)
    for level_idx in range(min_level_idx, len(CANONICAL_RECURSIVE_SEPARATORS) - 1):
        sep_name = CANONICAL_RECURSIVE_SEPARATORS[level_idx]
        cuts = find_separator_cuts(text, start, end, sep_name)
        if not cuts:
            continue

        if split_stats is not None:
            split_stats[sep_name] = split_stats.get(sep_name, 0) + 1

        leaves: list[tuple[int, int, str]] = []
        child_boundaries = cuts + [end]
        child_start = start
        last_piece_idx = len(child_boundaries) - 1
        for idx, child_end in enumerate(child_boundaries):
            # All pieces except the rightmost keep sep_name as their trailing separator label;
            # the rightmost inherits its parent's trailing boundary_label.
            child_label = sep_name if idx < last_piece_idx else boundary_label
            leaves.extend(
                recursive_split_interval(
                    text,
                    child_start,
                    child_end,
                    chunk_size=chunk_size,
                    min_level_idx=level_idx + 1,
                    boundary_label=child_label,
                    split_stats=split_stats,
                )
            )
            child_start = child_end
        return leaves

    # Level 5 final fallback: character-level split on indivisible oversized tokens.
    fallback_name = CANONICAL_RECURSIVE_SEPARATORS[-1]
    if split_stats is not None:
        split_stats[fallback_name] = split_stats.get(fallback_name, 0) + 1

    fallback_leaves: list[tuple[int, int, str]] = []
    pos = start
    while pos < end:
        nxt = min(pos + chunk_size, end)
        lbl = fallback_name if nxt < end else boundary_label
        fallback_leaves.append((pos, nxt, lbl))
        pos = nxt
    return fallback_leaves


def merge_and_overlap_leaf_units(
    leaf_units: list[tuple[int, int, str]],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Greedily merge contiguous leaf units up to ``chunk_size`` and carry complete overlap units.

    Implements ``complete_units_up_to_target``:
    - Each emitted chunk merges contiguous leaf spans whose combined length is ``<= chunk_size``.
    - Stops cleanly once the final leaf unit is covered (preventing redundant tail subset chunks).
    - At each internal transition before the last leaf, carries a trailing suffix of complete leaf
      units up to ``chunk_overlap`` characters ONLY if adding the next required leaf unit keeps the
      next chunk ``<= chunk_size`` (preventing non-advancing or redundant subset chunks).
    """
    if not leaf_units:
        return []

    m = len(leaf_units)
    emitted: list[dict[str, Any]] = []
    start_idx = 0
    prev_end: int | None = None
    next_actual_overlap = 0
    next_overlap_units = 0
    next_capped_by_next_unit = False

    while start_idx < m:
        chunk_start = leaf_units[start_idx][0]
        end_idx = start_idx + 1
        while end_idx < m and (leaf_units[end_idx][1] - chunk_start) <= chunk_size:
            end_idx += 1

        chunk_end = leaf_units[end_idx - 1][1]
        boundary_level = leaf_units[end_idx - 1][2] if end_idx < m else "page_end"
        actual_ov = 0 if prev_end is None else max(0, prev_end - chunk_start)

        emitted.append(
            {
                "cleaned_start_offset": chunk_start,
                "cleaned_end_offset": chunk_end,
                "boundary_level_selected": boundary_level,
                "merged_leaf_unit_count": end_idx - start_idx,
                "actual_overlap_with_previous": actual_ov,
                "overlap_units_carried": next_overlap_units,
                "overlap_capped_by_next_unit": next_capped_by_next_unit,
            }
        )

        if end_idx >= m:
            break

        # Choose smallest k in [start_idx + 1, end_idx] satisfying both:
        # 1) carried suffix length (chunk_end - leaf_units[k].start) <= chunk_overlap
        # 2) carried suffix + leaf_units[end_idx] <= chunk_size (guarantees >= 1 new unit covered!)
        chosen_k = end_idx
        capped = False
        next_unit_end = leaf_units[end_idx][1]
        cand = end_idx - 1
        while cand > start_idx:
            cand_start = leaf_units[cand][0]
            overlap_len = chunk_end - cand_start
            if overlap_len > chunk_overlap:
                break
            if (next_unit_end - cand_start) > chunk_size:
                capped = True
                break
            chosen_k = cand
            cand -= 1

        next_overlap_units = end_idx - chosen_k
        next_capped_by_next_unit = capped
        prev_end = chunk_end
        start_idx = chosen_k

    return emitted


def chunk_preprocessed_page_recursively(
    page_record: dict[str, Any],
    chunk_config: dict[str, Any],
    *,
    chunk_config_file_sha256: str,
    schema_version: str,
    config_version: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chunk one validated M02-C preprocessed page recursively strictly within page boundaries."""
    validated_cfg = validate_single_chunk_configuration(
        chunk_config, schema_version=schema_version
    )
    if validated_cfg["strategy"] != STRATEGY_RECURSIVE:
        raise ChunkingConfigError(
            f"chunk_preprocessed_page_recursively requires strategy '{STRATEGY_RECURSIVE}', "
            f"got {validated_cfg['strategy']!r}."
        )

    cleaned_text = page_record["cleaned_text"]
    page_len = len(cleaned_text)
    if page_len != int(page_record["cleaned_character_count"]):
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

    split_invocations: dict[str, int] = {name: 0 for name in CANONICAL_RECURSIVE_SEPARATORS}
    leaves = recursive_split_interval(
        cleaned_text,
        0,
        page_len,
        chunk_size=validated_cfg["chunk_size"],
        split_stats=split_invocations,
    )
    windows = merge_and_overlap_leaf_units(
        leaves,
        chunk_size=validated_cfg["chunk_size"],
        chunk_overlap=validated_cfg["chunk_overlap"],
    )

    chunks: list[dict[str, Any]] = []
    total_chunks = len(windows)
    boundary_selected_counts: dict[str, int] = {
        **{name: 0 for name in CANONICAL_RECURSIVE_SEPARATORS},
        "page_end": 0,
    }
    adjacent_overlaps: list[int] = []
    ranges: list[tuple[int, int]] = []

    for idx, win in enumerate(windows):
        cs = int(win["cleaned_start_offset"])
        ce = int(win["cleaned_end_offset"])
        ranges.append((cs, ce))
        b_lbl = win["boundary_level_selected"]
        boundary_selected_counts[b_lbl] = boundary_selected_counts.get(b_lbl, 0) + 1
        if idx > 0:
            adjacent_overlaps.append(int(win["actual_overlap_with_previous"]))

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
            extra_fields={
                "overlap_policy": validated_cfg["overlap_policy"],
                "boundary_level_selected": b_lbl,
                "actual_overlap_with_previous": int(win["actual_overlap_with_previous"]),
                "merged_leaf_unit_count": int(win["merged_leaf_unit_count"]),
                "overlap_units_carried": int(win["overlap_units_carried"]),
                "overlap_capped_by_next_unit": bool(win["overlap_capped_by_next_unit"]),
            },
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
        "recursive_telemetry": {
            "leaf_units_produced": len(leaves),
            "separator_split_invocations": split_invocations,
            "boundary_level_selected_counts": boundary_selected_counts,
            "adjacent_overlaps": adjacent_overlaps,
            "character_fallback_invocations": split_invocations["character_fallback"],
        },
    }
    return chunks, page_diag
