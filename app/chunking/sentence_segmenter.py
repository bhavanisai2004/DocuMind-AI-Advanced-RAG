"""Deterministic, contiguous sentence-interval segmentation for cleaned page text (M03-C).

Returns zero-based, half-open ``[start, end)`` Unicode code-point intervals so that
``"".join(text[s:e] for s, e in segmenter(text))`` reconstructs ``text`` exactly.
Every character including separators is preserved inside the interval that produced it.
"""

from __future__ import annotations

import re
from typing import Sequence


# ---------------------------------------------------------------------------
# Compiled patterns
# ---------------------------------------------------------------------------

# Common English abbreviations that should NOT trigger sentence splits.
# This is deliberately conservative: when in doubt, do NOT split.
_ABBREV_BEFORE_DOT: frozenset[str] = frozenset(
    {
        # Titles / honorifics
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "rev", "gen", "sgt",
        "capt", "col", "lt", "est", "approx", "govt", "dept", "univ",
        # Academic / technical
        "fig", "figs", "eq", "eqs", "sec", "secs", "tab", "tabs", "vol",
        "vols", "ref", "refs", "app", "apps", "no", "nos", "num", "pp",
        "al", "et", "vs", "viz", "cf", "eg", "ie", "nb", "etc",
        # Units and prefixes
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct",
        "nov", "dec",
        "mon", "tue", "wed", "thu", "fri", "sat", "sun",
        # Single uppercase letters that commonly precede dots (initials, section labels)
        # Covered dynamically below.
    }
)

# Pattern: capital single letter initial "A.", "B.", etc.
_SINGLE_UPPER_INITIAL_RE = re.compile(r"^[A-Z]$")

# Decimal number: digit before the dot (e.g. "3.14", "1.0", "0.65")
_DECIMAL_DOT_RE = re.compile(r"\d\Z")

# Digit or word-char after dot (DOI, URL path, version numbers like "v2.1")
_DIGIT_OR_WORD_AFTER_DOT_RE = re.compile(r"\A\d|\A[a-zA-Z]{1,10}\Z")

# URL/DOI/arXiv patterns that should suppress sentence breaks mid-identifier.
_URL_BEFORE_RE = re.compile(r"(?:https?://|www[.][a-z]|arxiv|doi)\S*\Z", re.IGNORECASE)

# Citation parenthetical: "(Author et al., 2017)" — look-behind for the comma-year
_CITATION_BEFORE_DOT_RE = re.compile(r",\s*\d{4}\Z")

# Closing delimiter characters that may follow sentence-terminal punctuation.
# Defined as a plain string to avoid quoting issues inside regex character classes.
_CLOSING_DELIM_CLASS = r")\]\u00bb\u203a\u2019\u201d"

# Sentence-terminal punctuation followed by optional closing delimiters.
_SENT_END_RE = re.compile("[.?!][" + _CLOSING_DELIM_CLASS + "]*\\Z")

# Uppercase, digit, or opening quotation mark starting the next token (new sentence).
_NEXT_SENT_START_RE = re.compile(
    r"\A[A-Z\d\u201c\u2018\u00C0-\u00D6\u00D8-\u00DE]"
)

# Hard paragraph break (two or more newlines, possibly with blanks between).
_PARA_BREAK_RE = re.compile(r"(\n[ \t]*\n+)")

# Single newline (potential soft line wrap in PDF).
_SINGLE_NL_RE = re.compile(r"(\n)")

# Any potential sentence-terminal:  '.', '?', '!'
_TERMINAL_PUNCT_RE = re.compile("[.?!][" + _CLOSING_DELIM_CLASS + "]*")

# Hard page boundary (form-feed)
_FORM_FEED_RE = re.compile(r"(\x0c)")


def _is_abbreviation_before_dot(before: str) -> bool:
    """Return True when the token immediately before a dot looks like an abbreviation."""
    # Last token = last run of word chars
    m = re.search(r"[A-Za-z]+\Z", before)
    if not m:
        return False
    token = m.group(0).lower()
    if token in _ABBREV_BEFORE_DOT:
        return True
    if _SINGLE_UPPER_INITIAL_RE.fullmatch(m.group(0)):
        return True
    return False


def _split_to_candidate_positions(text: str) -> list[int]:
    """Return sorted split positions (exclusive end) for every candidate boundary.

    Each position marks where a new segment *starts* (i.e. the previous segment
    ends at that position, exclusive).  Position 0 and ``len(text)`` are excluded.
    """
    n = len(text)
    if n == 0:
        return []

    positions: set[int] = set()

    # 1. Paragraph breaks (double newlines) — highest priority, always split.
    for m in _PARA_BREAK_RE.finditer(text):
        # The new segment starts AFTER the paragraph break separator.
        end = m.end()
        if 0 < end < n:
            positions.add(end)

    # 2. Sentence-terminal punctuation followed by whitespace and sentence-starter.
    for m in _TERMINAL_PUNCT_RE.finditer(text):
        punct_end = m.end()
        if punct_end >= n:
            continue
        # Consume trailing whitespace after the punctuation mark.
        ws_end = punct_end
        while ws_end < n and text[ws_end] in " \t\r":
            ws_end += 1
        # Skip newlines that are likely PDF soft line wraps (not paragraph breaks).
        # A single \n that is NOT followed by another blank line may just be wrap.
        if ws_end < n and text[ws_end] == "\n":
            # Check if it is a paragraph break (already handled above) or single wrap.
            # We only split at single \n here if the NEXT non-blank starts a new sentence.
            nl_end = ws_end + 1
            while nl_end < n and text[nl_end] in " \t":
                nl_end += 1
            if nl_end < n and text[nl_end] == "\n":
                # Double newline — paragraph break already captured; skip terminal punct split.
                continue
            ws_end = nl_end

        if ws_end >= n:
            continue

        before = text[:m.start()]
        after_char = text[ws_end] if ws_end < n else ""
        punct_char = m.group(0)[0]  # the first character (., ?, !)

        # Suppress split for '.' that is part of a decimal number.
        if punct_char == "." and _DECIMAL_DOT_RE.search(before):
            continue

        # Suppress split for '.' after an abbreviation token.
        if punct_char == "." and _is_abbreviation_before_dot(before):
            continue

        # Suppress split for '.' that looks like a URL/DOI segment.
        if punct_char == "." and _URL_BEFORE_RE.search(before):
            continue

        # Suppress split for '.' that looks like a citation pattern (",  2017.").
        if punct_char == "." and _CITATION_BEFORE_DOT_RE.search(before):
            continue

        # Suppress split when the character after whitespace is lowercase (not a new sentence).
        if after_char and after_char.islower():
            continue

        # Require next token starts with uppercase / digit / opening quote.
        if not _NEXT_SENT_START_RE.match(text[ws_end:]):
            continue

        if 0 < ws_end < n:
            positions.add(ws_end)

    return sorted(positions)


def segment_into_sentence_intervals(
    text: str,
    *,
    max_sentence_length: int | None = None,
) -> list[tuple[int, int]]:
    """Segment ``text`` into contiguous ``[start, end)`` sentence intervals.

    Every code-point in ``text`` belongs to exactly one interval and the
    concatenation of ``text[s:e]`` over all returned intervals equals ``text``.

    Parameters
    ----------
    text:
        Cleaned page text.  Never modified; returned slices reference ``text`` directly.
    max_sentence_length:
        When set, any interval longer than this limit is split further at the
        nearest whitespace boundary (conservative character-level fallback).
        ``None`` or ``0`` disables the length cap.

    Returns
    -------
    list[tuple[int, int]]
        Non-overlapping, non-empty, contiguous intervals covering ``[0, len(text))``.
        Returns ``[]`` for empty ``text``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}.")
    if not text:
        return []

    n = len(text)
    # Build raw intervals from candidate split positions.
    split_positions = _split_to_candidate_positions(text)

    raw_intervals: list[tuple[int, int]] = []
    prev = 0
    for pos in split_positions:
        if pos <= prev or pos >= n:
            continue
        raw_intervals.append((prev, pos))
        prev = pos
    raw_intervals.append((prev, n))

    # Remove empty intervals and validate that every character is covered.
    intervals = [(s, e) for s, e in raw_intervals if e > s]
    if not intervals:
        return [(0, n)]

    # Apply optional hard maximum sentence length cap.
    cap = int(max_sentence_length) if max_sentence_length and max_sentence_length > 0 else None
    if cap is not None:
        capped: list[tuple[int, int]] = []
        for s, e in intervals:
            while e - s > cap:
                # Find a whitespace split point near the cap boundary.
                split_at = s + cap
                # Walk backward to find whitespace.
                scan = split_at
                while scan > s and not text[scan].isspace():
                    scan -= 1
                if scan <= s:
                    # No whitespace found; hard-cut at cap.
                    scan = split_at
                else:
                    # Advance to end of whitespace run.
                    scan_end = scan
                    while scan_end < e and text[scan_end].isspace():
                        scan_end += 1
                    scan = scan_end if scan_end < e else scan
                if scan <= s:
                    scan = s + cap
                capped.append((s, min(scan, e)))
                s = min(scan, e)
            if s < e:
                capped.append((s, e))
        intervals = capped

    return intervals


def reconstruct_from_intervals(text: str, intervals: Sequence[tuple[int, int]]) -> str:
    """Reconstruct full text from a list of ``[start, end)`` intervals (validation helper)."""
    return "".join(text[s:e] for s, e in intervals)


def validate_intervals_cover_text(
    text: str,
    intervals: Sequence[tuple[int, int]],
) -> list[str]:
    """Return error messages if intervals do not partition ``[0, len(text))`` exactly."""
    errors: list[str] = []
    n = len(text)
    if not intervals:
        if n > 0:
            errors.append(f"Empty interval list does not cover text of length {n}.")
        return errors
    prev_end = 0
    for idx, (s, e) in enumerate(intervals):
        if s != prev_end:
            errors.append(f"Gap or overlap at interval[{idx}]: expected start={prev_end}, got {s}.")
        if e <= s:
            errors.append(f"Empty or inverted interval[{idx}]: [{s}, {e}).")
        if e > n:
            errors.append(f"Interval[{idx}] end={e} exceeds text length {n}.")
        prev_end = e
    if prev_end != n:
        errors.append(f"Intervals do not reach end of text: last_end={prev_end}, text_length={n}.")
    return errors


__all__ = [
    "reconstruct_from_intervals",
    "segment_into_sentence_intervals",
    "validate_intervals_cover_text",
]
