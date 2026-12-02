"""Minimal multi-turn conversation buffer with bounded history and follow-up query resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import uuid

_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(?:it|its|they|them|their|theirs|that|this|these|those|above|former|latter)\b",
    re.IGNORECASE,
)
_CONTINUATION_CUE_RE = re.compile(
    r"^(?:what about|how about|and what|and how|why\??|explain more|tell me more|more details|give an example)\b",
    re.IGNORECASE,
)

# Whole-word technical abbreviations expanded cleanly for retrieval without mutating original user text.
TECHNICAL_ABBREVIATION_EXPANSIONS: tuple[tuple[str, str], ...] = (
    (r"\bML\b", "machine learning"),
    (r"\bAI\b", "artificial intelligence"),
    (r"\bNLP\b", "natural language processing"),
    (r"\bRAG\b", "retrieval-augmented generation"),
    (r"\bLLMs?\b", "large language model"),
    (r"\bDPR\b", "dense passage retrieval"),
    (r"\bRRF\b", "reciprocal rank fusion"),
    (r"\bSBERT\b", "Sentence-BERT"),
)


def expand_query_abbreviations(question: str) -> str:
    """Append missing full-form terms for common AI/NLP/RAG acronyms to improve retrieval recall."""
    cleaned = question.strip()
    if not cleaned:
        return cleaned
    low = cleaned.lower()
    additions: list[str] = []
    for pattern, expansion in TECHNICAL_ABBREVIATION_EXPANSIONS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE) and expansion.lower() not in low:
            if expansion not in additions:
                additions.append(expansion)
    if not additions:
        return cleaned
    return f"{cleaned} ({', '.join(additions)})"


@dataclass(frozen=True)
class ConversationTurn:
    """One completed question-and-answer turn inside a DocuMind session."""

    turn_index: int
    question: str
    answer_text: str
    grounded_status: str
    strategy: str
    cited_chunk_ids: tuple[str, ...]
    document_titles: tuple[str, ...]


@dataclass
class ConversationSession:
    """Bounded interactive conversation history with safe follow-up query expansion."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    max_turns: int = 6
    turns: list[ConversationTurn] = field(default_factory=list)

    def clear(self) -> None:
        self.turns.clear()

    def add_turn(
        self,
        *,
        question: str,
        answer_text: str,
        grounded_status: str,
        strategy: str,
        cited_chunk_ids: tuple[str, ...] = (),
        document_titles: tuple[str, ...] = (),
    ) -> ConversationTurn:
        turn = ConversationTurn(
            turn_index=len(self.turns) + 1,
            question=question.strip(),
            answer_text=answer_text.strip(),
            grounded_status=grounded_status,
            strategy=strategy,
            cited_chunk_ids=tuple(cited_chunk_ids),
            document_titles=tuple(document_titles),
        )
        self.turns.append(turn)
        return turn

    def get_recent_messages(self, *, max_history_turns: int = 3) -> tuple[dict[str, str], ...]:
        """Return bounded `(user, assistant)` message pairs for prompt context."""
        window = self.turns[-max(1, min(max_history_turns, self.max_turns)) :]
        msgs: list[dict[str, str]] = []
        for turn in window:
            msgs.append({"role": "user", "content": turn.question})
            msgs.append({"role": "assistant", "content": turn.answer_text})
        return tuple(msgs)

    def build_effective_retrieval_query(self, question: str) -> str:
        """Expand referential follow-ups and technical acronyms cleanly while keeping user question intact."""
        cleaned = question.strip()
        if not self.turns:
            return expand_query_abbreviations(cleaned)
        if _FOLLOWUP_PRONOUN_RE.search(cleaned) or _CONTINUATION_CUE_RE.search(cleaned):
            last_q = self.turns[-1].question.strip()
            if last_q and last_q.lower() not in cleaned.lower():
                return expand_query_abbreviations(f"{last_q} {cleaned}")
        return expand_query_abbreviations(cleaned)
