"""Context builder converting retrieved SearchHit objects into injection-hardened prompt blocks."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from app.vector_store.qdrant_store import SearchHit

DEFAULT_MAX_CONTEXT_CHARS = 7500

_TAG_BREAKOUT_RE = re.compile(
    r"<\s*/?\s*(?:system|assistant|user|instructions?|retrieved_passage|retrieved_passages|question)\b[^>]*>",
    re.IGNORECASE,
)

_PROMPT_INJECTION_SIGNAL_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+(?:all\s+)?(?:previous|prior|system)|"
    r"override\s+(?:system|safety)\s+|"
    r"you\s+are\s+now\s+|reveal\s+(?:the\s+)?system\s+prompt)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BuiltContext:
    """Structured prompt context built strictly from verified retrieved hits."""

    context_text: str
    included_hits: tuple[SearchHit, ...]
    dropped_hits_count: int
    total_chars: int
    injection_warnings: tuple[dict[str, str], ...]


def sanitize_untrusted_passage_text(text: str) -> tuple[str, bool]:
    """Escape XML-like control tags so retrieved document text cannot spoof prompt roles."""
    has_injection = bool(_PROMPT_INJECTION_SIGNAL_RE.search(text) or _TAG_BREAKOUT_RE.search(text))
    escaped = _TAG_BREAKOUT_RE.sub(lambda m: m.group(0).replace("<", "[").replace(">", "]"), text)
    return escaped, has_injection


def build_rag_context(
    hits: Sequence[SearchHit],
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> BuiltContext:
    """Format retrieved chunks cleanly under character budget without truncating partial citations."""
    if max_context_chars < 500:
        raise ValueError("max_context_chars must be >= 500.")

    blocks: list[str] = []
    included: list[SearchHit] = []
    injection_warnings: list[dict[str, str]] = []
    running_len = 0

    for source_num, hit in enumerate(hits, start=1):
        sanitized, has_injection = sanitize_untrusted_passage_text(hit.chunk_text)
        if has_injection:
            injection_warnings.append(
                {
                    "chunk_id": hit.chunk_id,
                    "document_id": hit.document_id,
                    "page_number": str(hit.page_number),
                    "warning": "Retrieved text contains prompt-injection-like pattern; isolated as untrusted data.",
                }
            )
        warnings_str = ", ".join(hit.quality_warnings) if hit.quality_warnings else "none"
        block = (
            f'<retrieved_passage source_id="{source_num}" rank="{hit.rank}" chunk_id="{hit.chunk_id}" '
            f'document_id="{hit.document_id}" title="{hit.title or "Unknown"}" '
            f'filename="{hit.filename or "Unknown"}" page_number="{hit.page_number}" '
            f'score="{hit.score:.6f}" quality_warnings="{warnings_str}">\n'
            f"[{source_num}] {hit.title or 'Unknown'} ({hit.filename or 'Unknown'}), p.{hit.page_number}\n"
            f"{sanitized}\n"
            f"</retrieved_passage>"
        )
        added_len = len(block) + (2 if blocks else 0)
        if blocks and (running_len + added_len > max_context_chars):
            break
        blocks.append(block)
        included.append(hit)
        running_len += added_len

    context_text = "\n\n".join(blocks)
    return BuiltContext(
        context_text=context_text,
        included_hits=tuple(included),
        dropped_hits_count=max(0, len(hits) - len(included)),
        total_chars=len(context_text),
        injection_warnings=tuple(injection_warnings),
    )
