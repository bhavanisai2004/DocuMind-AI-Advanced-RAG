"""Provider-independent LLM interface, external transmission guards, and local extractive fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Protocol, Sequence

import requests

from app.chunking.sentence_segmenter import segment_into_sentence_intervals

LLM_CONTRACT_SCHEMA_VERSION = "1.0.0"

LLM_STATUS_ANSWERED = "ANSWERED"
LLM_STATUS_INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
LLM_STATUS_INCOMPLETE_RESPONSE = "INCOMPLETE_RESPONSE"

DEFAULT_MAX_OUTPUT_TOKENS = 1200

LLM_CLASSIFICATION_LOCAL_FALLBACK = "LOCAL_EXTRACTIVE_FALLBACK"
LLM_CLASSIFICATION_MOCK = "MOCK_TEST_PROVIDER"
LLM_CLASSIFICATION_EXTERNAL_API = "EXTERNAL_API_PROVIDER"
VALID_LLM_CLASSIFICATIONS = frozenset(
    {
        LLM_CLASSIFICATION_LOCAL_FALLBACK,
        LLM_CLASSIFICATION_MOCK,
        LLM_CLASSIFICATION_EXTERNAL_API,
    }
)

DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient information in the retrieved documents to answer this question."
)
DEFAULT_MIN_COSINE_SCORE = 0.62
DEFAULT_MIN_CONCEPT_COVERAGE = 0.45

SCORE_SCALE_COSINE = "cosine_similarity"
SCORE_SCALE_BM25 = "bm25_okapi"
SCORE_SCALE_RRF = "rrf_fusion"
SCORE_SCALE_CROSS_ENCODER = "cross_encoder_logit"
VALID_SCORE_SCALES = frozenset(
    {
        SCORE_SCALE_COSINE,
        SCORE_SCALE_BM25,
        SCORE_SCALE_RRF,
        SCORE_SCALE_CROSS_ENCODER,
    }
)

DEFAULT_GEMINI_MODEL_ID = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
ENV_GEMINI_API_KEY = "GEMINI_API_KEY"

ENV_ALLOW_EXTERNAL_LLM = "DOCUMIND_ALLOW_EXTERNAL_LLM"
ENV_ALLOW_EXTERNAL_CORPUS = "DOCUMIND_ALLOW_EXTERNAL_CORPUS"

_SECRET_KEY_MARKERS = ("secret", "password", "token", "api_key", "authorization", "credential")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "aspect", "aspects", "at", "be", "been",
        "being", "by", "can", "compare", "compared", "conclude", "could",
        "describe", "did", "do", "does", "doing", "done", "explain", "for",
        "from", "had", "has", "have", "how", "i", "in", "into", "is", "it",
        "its", "made", "main", "may", "mean", "method", "methods", "metric",
        "metrics", "more", "of", "on", "or", "paper", "part", "parts",
        "primary", "purpose", "question", "say", "section", "should", "show",
        "some", "step", "steps", "such", "tell", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "three", "to",
        "two", "use", "used", "using", "very", "was", "way", "ways", "were",
        "what", "when", "where", "which", "who", "whose", "why", "will", "with",
        "work", "would", "you", "your",
    }
)

_GENERIC_FOLLOWUP_ACRONYMS = frozenset({"AI", "ML", "NLP", "QA", "RAG", "IR", "LLM", "LLMS"})

_INJECTION_LINE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+|"
    r"reveal\s+(?:your\s+)?system\s+prompt|"
    r"you\s+are\s+now\s+|<\s*/?\s*(?:system|assistant|instructions?|retrieved_passages?)\s*>|"
    r"\[/?INST\]|BEGIN\s+SYSTEM\s+PROMPT)",
    re.IGNORECASE,
)

_CITATION_TAG_RE = re.compile(r"\[([^\[\]]{1,160})\]")
_PAPER_TOKEN_BRACKETS = frozenset({"CLS", "SEP", "MASK", "PAD", "UNK", "BOS", "EOS", "TODO"})
_NUMERIC_CITATION_INNER_RE = re.compile(
    r"^(?:sources?\s*)?\d+(?:\s*[,;&]\s*(?:sources?\s*)?\d+)*$", re.IGNORECASE
)
_INLINE_PAPER_REF_RE = re.compile(r"\s*\[\d+(?:\s*[-–,;]\s*\d+)*\]")
_CHUNK_REF_HINT_RE = re.compile(r"^(?:doc|chunk)_|__")


def _strip_raw_paper_ref_brackets(text: str) -> str:
    """Remove academic reference numbers like `[3]` or `[26], [32]` inside extracted PDF prose."""
    cleaned = _INLINE_PAPER_REF_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([.,;:])", r"\1", cleaned)).strip()


def find_unfinished_citation_bracket(text: str) -> str | None:
    """Detect unclosed '[' brackets (ignoring escaped '\\[') indicative of truncated output."""
    depth = 0
    last_open = -1
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in "[]":
            i += 2
            continue
        if ch == "[":
            if depth > 0:
                return f"Nested/unfinished citation bracket near offset {last_open}."
            depth += 1
            last_open = i
        elif ch == "]":
            if depth > 0:
                depth -= 1
        i += 1
    if depth != 0:
        return f"Unfinished citation bracket near: {text[max(0, last_open):].strip()!r}."
    return None


def _response_looks_incomplete(text: str, finish_reason: str | None) -> tuple[bool, str | None]:
    """Detect truncated/filtered LLM output via finish_reason, unclosed brackets, or dangling LaTeX."""
    stripped = text.strip()
    if not stripped:
        return True, "Empty LLM response text."
    reason_low = str(finish_reason or "").strip().lower()
    if reason_low in ("length", "max_tokens"):
        return True, f"Response truncated at token limit (finish_reason={finish_reason!r})."
    if reason_low in ("content_filter", "safety", "recitation", "blocklist"):
        return True, f"Response blocked by safety/content policy (finish_reason={finish_reason!r})."
    bracket_err = find_unfinished_citation_bracket(stripped)
    if bracket_err is not None:
        return True, bracket_err
    # Check even count of unescaped $$ display-math fences and ``` code blocks
    unescaped_dd = len(re.findall(r"(?<!\\)\$\$", stripped))
    if unescaped_dd % 2 != 0:
        return True, "Unclosed display-math block '$$' detected in response."
    if stripped.count("```") % 2 != 0:
        return True, "Unclosed code fence '```' detected in response."
    return False, None


def extract_citation_chunk_ids(answer_text: str) -> tuple[str, ...]:
    """Extract ordered unique explicit `chunk_id` tags inside an answer string."""
    seen: list[str] = []
    for match in _CITATION_TAG_RE.finditer(answer_text):
        inner = match.group(1).strip()
        for part in re.split(r"\s*[,;]\s*", inner):
            candidate = part.strip()
            if candidate and _CHUNK_REF_HINT_RE.search(candidate) and candidate not in seen:
                seen.append(candidate)
    return tuple(seen)


class LLMError(RuntimeError):
    """Base exception for DocuMind RAG LLM generation and policy errors."""


class LLMConfigError(LLMError):
    """Raised when LLM configuration is malformed or risks leaking credentials."""


class LLMAuthorizationError(LLMError):
    """Raised when external API or real corpus transmission is attempted without authorization."""


class LLMExecutionError(LLMError):
    """Raised when a configured LLM provider fails during inference."""


class LLMValidationError(LLMError):
    """Raised when an LLM request or response breaks schema or grounding contracts."""


def _reject_secret_keys(mapping: dict[str, Any], *, label: str) -> None:
    for raw_key in mapping:
        lower = str(raw_key).lower()
        if any(marker in lower for marker in _SECRET_KEY_MARKERS):
            raise LLMConfigError(
                f"{label} cannot contain secret-bearing key {raw_key!r}; "
                "store credentials only in environment variables."
            )


def extract_citation_chunk_ids(answer_text: str) -> tuple[str, ...]:
    """Extract ordered unique chunk_id citations written as ``[chunk_id]`` inside an answer."""
    seen: list[str] = []
    for match in _CITATION_TAG_RE.finditer(answer_text):
        candidate = match.group(1).strip()
        if candidate.isdigit():
            continue
        if ("__" in candidate or candidate.startswith(("doc_", "chunk_"))) and candidate not in seen:
            seen.append(candidate)
    return tuple(seen)


def _dehyphenate_text(text: str) -> str:
    """Repair soft PDF line-wrap hyphens and collapse whitespace cleanly for matching/display."""
    rejoined = re.sub(r"([A-Za-z])-\s*\r?\n\s*([A-Za-z])", r"\1\2", text)
    return re.sub(r"\s+", " ", rejoined).strip()


def _tokenize_terms(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*", text)


def _stem_token(token: str) -> str:
    low = token.lower()
    for suffix in ("tions", "ation", "ments", "ingly", "edly", "ies", "ing", "ers", "ed", "es", "s"):
        if len(low) > len(suffix) + 3 and low.endswith(suffix):
            return low[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return low


def _extract_query_signals(query_text: str) -> tuple[list[str], list[str]]:
    """Extract salient lowercase stems/words and distinctive named/alphanumeric entities."""
    raw_tokens = _tokenize_terms(query_text)
    salient: list[str] = []
    distinctive: list[str] = []

    for idx, tok in enumerate(raw_tokens):
        sub_parts = re.split(r"[-_.]", tok) if any(ch in tok for ch in "-_.") else [tok]
        for sub in sub_parts:
            low = sub.lower()
            if len(low) < 2 or low in _STOPWORDS:
                continue
            if low not in salient:
                salient.append(low)

        # Preserve compound/distinctive proper names, acronyms, and versioned identifiers.
        clean_low = tok.lower()
        has_digit = any(ch.isdigit() for ch in tok)
        is_acronym = tok.isupper() and len(tok) >= 2 and tok not in _GENERIC_FOLLOWUP_ACRONYMS
        is_mixed_case = any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)
        is_mid_proper = idx > 0 and tok[0].isupper() and clean_low not in _STOPWORDS
        if (has_digit or is_acronym or is_mixed_case or is_mid_proper) and clean_low not in _STOPWORDS:
            if tok not in distinctive:
                distinctive.append(tok)

    return salient, distinctive


def _term_present_in_text(term: str, haystack_lower: str, haystack_tokens: set[str], haystack_stems: set[str]) -> bool:
    low = term.lower()
    if low in haystack_tokens:
        return True
    stem = _stem_token(low)
    if stem in haystack_stems:
        return True
    if len(low) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(low[: max(4, len(low) - 1)])}[a-z0-9]*", haystack_lower):
        return True
    # Support dashed terms appearing joined or spaced in PDF prose (e.g., "Sentence-BERT").
    parts = [p for p in re.split(r"[-_.]", low) if len(p) >= 2]
    if len(parts) > 1 and all(p in haystack_lower for p in parts):
        return True
    return False


@dataclass(frozen=True)
class LLMProviderMetadata:
    """Validated non-secret identity metadata describing an LLM provider."""

    provider_id: str
    model_id: str
    is_mock: bool
    is_external_api: bool
    requires_external_transmission: bool
    classification: str
    api_key_env_var: str | None = None
    endpoint_url: str | None = None
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    temperature: float = 0.0
    extra_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.provider_id or not self.provider_id.strip():
            raise LLMConfigError("provider_id must be a non-empty string.")
        if not self.model_id or not self.model_id.strip():
            raise LLMConfigError("model_id must be a non-empty string.")
        if self.classification not in VALID_LLM_CLASSIFICATIONS:
            raise LLMConfigError(f"Unsupported LLM classification {self.classification!r}.")
        _reject_secret_keys(dict(self.extra_config), label="extra_config")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMGenerationRequest:
    """Provider-independent generation input payload containing bounded prompt & evidence."""

    question: str
    system_prompt: str
    user_prompt: str
    messages: tuple[dict[str, str], ...]
    retrieved_evidence: tuple[dict[str, Any], ...]
    conversation_history: tuple[dict[str, str], ...] = ()
    effective_query: str = ""
    score_scale: str = SCORE_SCALE_COSINE
    retrieval_mode: str = "dense"
    temperature: float = 0.0
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    contains_real_corpus_data: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise LLMValidationError("question must be a non-empty string.")
        if self.score_scale not in VALID_SCORE_SCALES:
            raise LLMValidationError(f"Unsupported score_scale {self.score_scale!r}.")
        if self.max_output_tokens < 16 or self.max_output_tokens > 4096:
            raise LLMValidationError("max_output_tokens must be in [16, 4096].")


@dataclass(frozen=True)
class LLMGenerationResponse:
    """Validated structured response emitted by any DocuMind LLM provider."""

    answer_text: str
    provider_id: str
    model_id: str
    is_mock: bool
    is_external_api: bool
    grounded_status: str
    cited_chunk_ids: tuple[str, ...]
    latency_ms: float
    finish_reason: str | None = None
    insufficiency_reason: str | None = None
    raw_response_metadata: dict[str, Any] = field(default_factory=dict)


class LLMProvider(Protocol):
    """Unified provider-independent LLM interface for local fallback, mock, and API LLMs."""

    @property
    def metadata(self) -> LLMProviderMetadata:
        ...

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        ...


def _read_dotenv_env(var_name: str, dotenv_path: Path | None = None) -> str:
    """Safely read an optional single key from workspace `.env` without mutating os.environ."""
    p = dotenv_path if dotenv_path is not None else (Path(__file__).resolve().parents[2] / ".env")
    if not p.is_file():
        return ""
    try:
        # Use utf-8-sig so files created via PowerShell `-Encoding utf8` (with BOM) parse cleanly.
        for raw_line in p.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            if k.strip() == var_name:
                return v.strip().strip('"').strip("'")
    except OSError:
        return ""
    return ""


def _read_windows_user_env(var_name: str) -> str:
    """Safely inspect Windows HKCU\\Environment in case `setx` was run in another terminal."""
    if os.name != "nt":
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            val, _ = winreg.QueryValueEx(key, var_name)
            return str(val).strip()
    except OSError:
        return ""


def _lookup_runtime_env_var(var_name: str) -> str:
    """Resolve non-logged runtime environment variable across process env, `.env`, and HKCU."""
    direct = os.environ.get(var_name, "").strip()
    if direct:
        return direct
    from_file = _read_dotenv_env(var_name)
    if from_file:
        return from_file
    return _read_windows_user_env(var_name)


def guard_external_llm_transmission(
    metadata: LLMProviderMetadata,
    request: LLMGenerationRequest,
    *,
    allow_external_api: bool,
    allow_real_corpus_transmission: bool,
) -> None:
    """Fail closed unless explicit programmatic and environment authorization exists for remote API calls."""
    if not metadata.is_external_api and not metadata.requires_external_transmission:
        return
    if not allow_external_api or _lookup_runtime_env_var(ENV_ALLOW_EXTERNAL_LLM) != "1":
        raise LLMAuthorizationError(
            f"External LLM provider '{metadata.provider_id}' is blocked: external API transmission "
            f"is unauthorized (requires explicit allow_external_api=True and {ENV_ALLOW_EXTERNAL_LLM}=1)."
        )
    if request.contains_real_corpus_data and (
        not allow_real_corpus_transmission
        or _lookup_runtime_env_var(ENV_ALLOW_EXTERNAL_CORPUS) != "1"
    ):
        raise LLMAuthorizationError(
            f"External transmission of real corpus passages via '{metadata.provider_id}' is blocked "
            f"(requires explicit allow_real_corpus_transmission=True and {ENV_ALLOW_EXTERNAL_CORPUS}=1)."
        )


_BIBLIO_HEADER_RE = re.compile(
    r"(?:proceedings\s+of\s+the\s+(?:19|20)\d{2}|@\w+\.\w+|department\s+of\s+computer\s+science|"
    r"association\s+for\s+computational\s+linguistics)",
    re.IGNORECASE,
)


def _select_grounded_sentences(
    *,
    query_for_matching: str,
    retrieved_evidence: Sequence[dict[str, Any]],
    score_scale: str = SCORE_SCALE_COSINE,
    min_score: float,
    min_concept_coverage: float,
    max_sentences: int = 3,
) -> tuple[str, list[str], str | None]:
    """Deterministically evaluate evidence sufficiency and select grounded extractive sentences."""
    if not retrieved_evidence:
        return LLM_STATUS_INSUFFICIENT_EVIDENCE, [], "No passages retrieved from the selected collection."

    top_score = float(retrieved_evidence[0].get("score", 0.0))
    # Never apply dense cosine threshold directly to BM25, RRF, or cross-encoder scores.
    if score_scale == SCORE_SCALE_COSINE:
        if top_score < min_score:
            return (
                LLM_STATUS_INSUFFICIENT_EVIDENCE,
                [],
                f"Top cosine similarity score ({top_score:.4f}) is below threshold ({min_score:.2f}).",
            )
    elif score_scale in (SCORE_SCALE_BM25, SCORE_SCALE_RRF):
        if top_score <= 0.0:
            return (
                LLM_STATUS_INSUFFICIENT_EVIDENCE,
                [],
                f"Top {score_scale} score ({top_score:.6f}) indicates no matching retrieval evidence.",
            )
    elif score_scale == SCORE_SCALE_CROSS_ENCODER:
        # Cross-encoder logits are unbounded; inspect component dense score only if present & check concept match.
        dense_comp = retrieved_evidence[0].get("dense_score")
        if dense_comp is not None and float(dense_comp) < min_score and top_score <= -5.0:
            return (
                LLM_STATUS_INSUFFICIENT_EVIDENCE,
                [],
                f"Low cross-encoder logit ({top_score:.4f}) with weak dense component ({float(dense_comp):.4f}).",
            )

    salient_terms, distinctive_entities = _extract_query_signals(query_for_matching)

    combined_parts: list[str] = []
    for ev in retrieved_evidence:
        title = str(ev.get("title") or "")
        body = _dehyphenate_text(str(ev.get("chunk_text") or ""))
        combined_parts.append(f"{title} {body}")
    haystack_lower = " ".join(combined_parts).lower()
    haystack_tokens = {t.lower() for t in _tokenize_terms(haystack_lower)}
    haystack_stems = {_stem_token(t) for t in haystack_tokens}

    missing_entities = [
        ent
        for ent in distinctive_entities
        if not _term_present_in_text(ent, haystack_lower, haystack_tokens, haystack_stems)
    ]
    if missing_entities and top_score < 0.92:
        return (
            LLM_STATUS_INSUFFICIENT_EVIDENCE,
            [],
            f"Distinctive query entities absent from retrieved passages: {missing_entities}.",
        )

    matched_salient = [
        term
        for term in salient_terms
        if _term_present_in_text(term, haystack_lower, haystack_tokens, haystack_stems)
    ]
    coverage = (len(matched_salient) / len(salient_terms)) if salient_terms else 1.0
    if len(salient_terms) >= 2 and coverage < min_concept_coverage:
        return (
            LLM_STATUS_INSUFFICIENT_EVIDENCE,
            [],
            f"Insufficient concept overlap across retrieved passages ({len(matched_salient)}/{len(salient_terms)} terms).",
        )

    # Rank candidate sentences across top passages while avoiding duplicates and injection directives.
    candidates: list[tuple[float, int, str, str]] = []
    seen_norm: set[str] = set()
    for ev_idx, ev in enumerate(retrieved_evidence):
        cid = str(ev["chunk_id"])
        ev_score = float(ev.get("score", 0.0))
        cleaned_chunk = _dehyphenate_text(str(ev.get("chunk_text") or ""))
        for s_start, s_end in segment_into_sentence_intervals(cleaned_chunk):
            sent = cleaned_chunk[s_start:s_end].strip()
            if len(sent) < 25 or _INJECTION_LINE_RE.search(sent) or _BIBLIO_HEADER_RE.search(sent):
                continue
            sent_norm = re.sub(r"\W+", " ", sent.lower()).strip()
            if not sent_norm or sent_norm in seen_norm:
                continue
            sent_tokens = {t.lower() for t in _tokenize_terms(sent)}
            sent_stems = {_stem_token(t) for t in sent_tokens}
            hits = sum(
                1
                for term in salient_terms
                if _term_present_in_text(term, sent.lower(), sent_tokens, sent_stems)
            )
            term_ratio = (hits / len(salient_terms)) if salient_terms else 0.0
            if hits == 0 and ev_idx > 0:
                continue
            readability_adj = 0.06 if sent[0].isupper() else (-0.12 if sent[0].islower() else 0.0)
            boilerplate_penalty = (
                -0.35
                if (
                    "https://developers.google.com" in sent
                    or "for more information." in sent.lower()
                    or "click the icon" in sent.lower()
                    or "11/25/26," in sent
                    or "#fundamentals" in sent.lower()
                    or "page summary this page contains" in sent.lower()
                )
                else 0.0
            )
            combined_rank = (
                (0.45 * ev_score)
                + (0.55 * term_ratio)
                + readability_adj
                + boilerplate_penalty
                + (-0.05 if "?" in sent else 0.0)
            )
            candidates.append((combined_rank, ev_idx, sent, cid))
            seen_norm.add(sent_norm)

    if not candidates:
        return (
            LLM_STATUS_INSUFFICIENT_EVIDENCE,
            [],
            "Retrieved passages contained no clean grounded supporting sentences matching the query.",
        )

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen_lines: list[str] = []
    for _score, ev_idx, sent, _cid in candidates[:max_sentences]:
        clean_sent = _strip_raw_paper_ref_brackets(sent)
        source_num = ev_idx + 1
        chosen_lines.append(f"{clean_sent} [{source_num}]")

    return LLM_STATUS_ANSWERED, chosen_lines, None


class LocalExtractiveLLMProvider:
    """100% local deterministic extractive fallback requiring zero extra RAM or network access."""

    def __init__(
        self,
        *,
        min_cosine_score: float = DEFAULT_MIN_COSINE_SCORE,
        min_concept_coverage: float = DEFAULT_MIN_CONCEPT_COVERAGE,
        max_sentences: int = 3,
    ) -> None:
        self._min_score = float(min_cosine_score)
        self._min_coverage = float(min_concept_coverage)
        self._max_sentences = int(max_sentences)
        self._metadata = LLMProviderMetadata(
            provider_id="local_extractive_fallback",
            model_id="extractive-sentence-ranker-v1",
            is_mock=False,
            is_external_api=False,
            requires_external_transmission=False,
            classification=LLM_CLASSIFICATION_LOCAL_FALLBACK,
            max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
            temperature=0.0,
            extra_config={
                "min_cosine_score": self._min_score,
                "min_concept_coverage": self._min_coverage,
                "max_sentences": self._max_sentences,
            },
        )

    @property
    def metadata(self) -> LLMProviderMetadata:
        return self._metadata

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        t0 = time.perf_counter()
        match_query = request.effective_query.strip() or request.question.strip()
        status, cited_lines, reason = _select_grounded_sentences(
            query_for_matching=match_query,
            retrieved_evidence=request.retrieved_evidence,
            score_scale=request.score_scale,
            min_score=self._min_score,
            min_concept_coverage=self._min_coverage,
            max_sentences=self._max_sentences,
        )
        if status == LLM_STATUS_INSUFFICIENT_EVIDENCE:
            answer_text = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
            cited_ids: tuple[str, ...] = ()
        else:
            answer_text = " ".join(cited_lines)
            # Map numbered citations `[1]`, `[2]` cleanly back to exact chunk_ids
            resolved_cids: list[str] = []
            for m in re.finditer(r"\[(\d+)\]$|\[(\d+)\](?=\s|$)", answer_text):
                idx = int(m.group(1) or m.group(2))
                if 1 <= idx <= len(request.retrieved_evidence):
                    cid = str(request.retrieved_evidence[idx - 1]["chunk_id"])
                    if cid not in resolved_cids:
                        resolved_cids.append(cid)
            cited_ids = tuple(resolved_cids)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMGenerationResponse(
            answer_text=answer_text,
            provider_id=self._metadata.provider_id,
            model_id=self._metadata.model_id,
            is_mock=False,
            is_external_api=False,
            grounded_status=status,
            cited_chunk_ids=cited_ids,
            latency_ms=latency_ms,
            finish_reason="stop",
            insufficiency_reason=reason,
            raw_response_metadata={"mode": "local_extractive_fallback"},
        )


class MockLLMProvider:
    """Deterministic mock LLM provider strictly for offline synthetic unit testing."""

    def __init__(
        self,
        *,
        response_fn: Callable[[LLMGenerationRequest], str] | None = None,
        provider_id: str = "mock_llm_provider",
        model_id: str = "mock-rag-llm-v1",
    ) -> None:
        self._response_fn = response_fn
        self._metadata = LLMProviderMetadata(
            provider_id=provider_id,
            model_id=model_id,
            is_mock=True,
            is_external_api=False,
            requires_external_transmission=False,
            classification=LLM_CLASSIFICATION_MOCK,
        )

    @property
    def metadata(self) -> LLMProviderMetadata:
        return self._metadata

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        t0 = time.perf_counter()
        if self._response_fn is not None:
            text = str(self._response_fn(request)).strip()
        elif request.retrieved_evidence:
            top = request.retrieved_evidence[0]
            text = f"Based on the retrieved context: {_dehyphenate_text(str(top['chunk_text']))[:180]} [{top['chunk_id']}]"
        else:
            text = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
        status = (
            LLM_STATUS_INSUFFICIENT_EVIDENCE
            if DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE.lower() in text.lower()
            else LLM_STATUS_ANSWERED
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMGenerationResponse(
            answer_text=text,
            provider_id=self._metadata.provider_id,
            model_id=self._metadata.model_id,
            is_mock=True,
            is_external_api=False,
            grounded_status=status,
            cited_chunk_ids=extract_citation_chunk_ids(text),
            latency_ms=latency_ms,
        )


def _normalize_openai_urls(
    *,
    base_url: str | None,
    endpoint_url: str | None,
    default_endpoint: str = "https://api.openai.com/v1/chat/completions",
) -> tuple[str, str]:
    """Resolve OpenAI-compatible `(chat_completions_url, models_url)` without modifying model IDs."""
    if base_url is not None:
        cleaned = base_url.strip().rstrip("/")
        if cleaned.endswith("/chat/completions"):
            return cleaned, cleaned[: -len("/chat/completions")] + "/models"
        return f"{cleaned}/chat/completions", f"{cleaned}/models"
    raw = (endpoint_url or default_endpoint).strip().rstrip("/")
    if raw.endswith("/chat/completions"):
        return raw, raw[: -len("/chat/completions")] + "/models"
    return f"{raw}/chat/completions", f"{raw}/models"


class OpenAICompatibleLLMProvider:
    """Lightweight external API LLM adapter with fail-closed transmission authorization."""

    def __init__(
        self,
        *,
        model_id: str = "gpt-4o-mini",
        endpoint_url: str | None = None,
        base_url: str | None = None,
        api_key_env_var: str = "LLM_API_KEY",
        provider_id: str = "openai_compatible_api",
        timeout_seconds: float = 30.0,
        allow_external_api: bool = False,
        allow_real_corpus_transmission: bool = False,
    ) -> None:
        chat_url, models_url = _normalize_openai_urls(
            base_url=base_url, endpoint_url=endpoint_url
        )
        self._api_key_env_var = api_key_env_var
        self._endpoint_url = chat_url
        self._models_url = models_url
        self._timeout_seconds = float(timeout_seconds)
        self._allow_external_api = bool(allow_external_api)
        self._allow_real_corpus_transmission = bool(allow_real_corpus_transmission)
        self._metadata = LLMProviderMetadata(
            provider_id=provider_id,
            model_id=model_id,
            is_mock=False,
            is_external_api=True,
            requires_external_transmission=True,
            classification=LLM_CLASSIFICATION_EXTERNAL_API,
            api_key_env_var=api_key_env_var,
            endpoint_url=chat_url,
            extra_config={"models_url": models_url},
        )

    @property
    def metadata(self) -> LLMProviderMetadata:
        return self._metadata

    def has_api_key_configured(self) -> bool:
        return bool(_lookup_runtime_env_var(self._api_key_env_var))

    def _read_api_key_or_raise(self) -> str:
        api_key = _lookup_runtime_env_var(self._api_key_env_var)
        if not api_key:
            raise LLMConfigError(
                f"Environment variable '{self._api_key_env_var}' is empty or unset."
            )
        return api_key

    def verify_model_availability(self) -> dict[str, Any]:
        """Check whether configured exact `model_id` is listed by the provider's `/models` endpoint."""
        probe_req = LLMGenerationRequest(
            question="Model availability verification probe",
            system_prompt="probe",
            user_prompt="probe",
            messages=({"role": "user", "content": "probe"},),
            retrieved_evidence=(),
            contains_real_corpus_data=False,
        )
        guard_external_llm_transmission(
            self._metadata,
            probe_req,
            allow_external_api=self._allow_external_api,
            allow_real_corpus_transmission=self._allow_real_corpus_transmission,
        )
        api_key = self._read_api_key_or_raise()
        t0 = time.perf_counter()
        try:
            resp = requests.get(
                self._models_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=self._timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
        except requests.Timeout as exc:
            raise LLMExecutionError("Model availability check timed out cleanly.") from exc
        except Exception as exc:
            raise LLMExecutionError(
                f"Model availability check failed cleanly ({type(exc).__name__})."
            ) from exc

        raw_models = payload.get("data", payload.get("models", []))
        available_ids: list[str] = []
        for item in raw_models:
            if isinstance(item, dict) and "id" in item:
                available_ids.append(str(item["id"]))
            elif isinstance(item, dict) and "name" in item:
                available_ids.append(str(item["name"]).split("/")[-1])
        is_available = (
            self._metadata.model_id in available_ids
            or f"models/{self._metadata.model_id}" in available_ids
        )
        return {
            "provider_id": self._metadata.provider_id,
            "requested_model_id": self._metadata.model_id,
            "available": is_available,
            "checked_models_count": len(available_ids),
            "models_url": self._models_url,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        guard_external_llm_transmission(
            self._metadata,
            request,
            allow_external_api=self._allow_external_api,
            allow_real_corpus_transmission=self._allow_real_corpus_transmission,
        )
        api_key = self._read_api_key_or_raise()
        t0 = time.perf_counter()

        token_budget = max(int(request.max_output_tokens), 1200)
        attempts = 0
        payload: dict[str, Any] = {}
        text = ""
        finish_reason: str | None = None
        last_incomplete_reason: str | None = None

        while attempts < 2:
            attempts += 1
            try:
                resp = requests.post(
                    self._endpoint_url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._metadata.model_id,
                        "messages": list(request.messages),
                        "temperature": request.temperature,
                        "max_tokens": token_budget,
                    },
                    timeout=self._timeout_seconds,
                )
                resp.raise_for_status()
                payload = resp.json()
                choice = payload["choices"][0]
                finish_reason = choice.get("finish_reason")
                text = str(choice["message"].get("content") or "").strip()
            except requests.Timeout as exc:
                raise LLMExecutionError("External API request timed out cleanly.") from exc
            except Exception as exc:
                raise LLMExecutionError(
                    f"External API generation failed cleanly ({type(exc).__name__})."
                ) from exc

            is_incomplete, inc_reason = _response_looks_incomplete(text, finish_reason)
            if not is_incomplete:
                break
            last_incomplete_reason = inc_reason
            reason_low = str(finish_reason or "").lower()
            if reason_low in ("content_filter", "safety", "recitation", "blocklist"):
                raise LLMExecutionError(inc_reason or "External LLM response blocked.")
            token_budget = min(max(token_budget * 2, 1800), 2400)
        else:
            raise LLMExecutionError(
                last_incomplete_reason or f"External LLM response incomplete (finish_reason={finish_reason!r})."
            )

        status = (
            LLM_STATUS_INSUFFICIENT_EVIDENCE
            if DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE.lower() in text.lower()
            else LLM_STATUS_ANSWERED
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMGenerationResponse(
            answer_text=text,
            provider_id=self._metadata.provider_id,
            model_id=self._metadata.model_id,
            is_mock=False,
            is_external_api=True,
            grounded_status=status,
            cited_chunk_ids=extract_citation_chunk_ids(text),
            latency_ms=latency_ms,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            raw_response_metadata={
                "usage": payload.get("usage", {}),
                "finish_reason": finish_reason,
                "attempts": attempts,
            },
        )


class GeminiOpenAIProvider(OpenAICompatibleLLMProvider):
    """Google Gemini OpenAI-compatible adapter targeting `gemini-3.5-flash-lite` cleanly."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_GEMINI_MODEL_ID,
        base_url: str = DEFAULT_GEMINI_OPENAI_BASE_URL,
        api_key_env_var: str = ENV_GEMINI_API_KEY,
        timeout_seconds: float = 30.0,
        allow_external_api: bool = False,
        allow_real_corpus_transmission: bool = False,
    ) -> None:
        super().__init__(
            model_id=model_id,
            base_url=base_url,
            api_key_env_var=api_key_env_var,
            provider_id="gemini_openai_api",
            timeout_seconds=timeout_seconds,
            allow_external_api=allow_external_api,
            allow_real_corpus_transmission=allow_real_corpus_transmission,
        )


def resolve_gemini_or_fallback(
    *,
    allow_external_api: bool = False,
    allow_real_corpus_transmission: bool = False,
) -> tuple[LLMProvider, dict[str, Any]]:
    """Select authorized Gemini provider if credentials & consent exist, else local extractive fallback."""
    gemini = GeminiOpenAIProvider(
        allow_external_api=allow_external_api,
        allow_real_corpus_transmission=allow_real_corpus_transmission,
    )
    has_key = gemini.has_api_key_configured()
    ext_llm_env = _lookup_runtime_env_var(ENV_ALLOW_EXTERNAL_LLM) == "1"
    ext_corpus_env = _lookup_runtime_env_var(ENV_ALLOW_EXTERNAL_CORPUS) == "1"
    authorized = (
        allow_external_api
        and allow_real_corpus_transmission
        and ext_llm_env
        and ext_corpus_env
        and has_key
    )
    if authorized:
        return gemini, {
            "active_provider_id": gemini.metadata.provider_id,
            "active_model_id": gemini.metadata.model_id,
            "gemini_configured_model": DEFAULT_GEMINI_MODEL_ID,
            "gemini_base_url": DEFAULT_GEMINI_OPENAI_BASE_URL,
            "gemini_api_key_present": True,
            "external_transmission_authorized": True,
            "fallback_active": False,
        }
    fallback = LocalExtractiveLLMProvider()
    reasons: list[str] = []
    if not has_key:
        reasons.append(f"{ENV_GEMINI_API_KEY} unset")
    if not (allow_external_api and ext_llm_env):
        reasons.append(f"external API transmission unauthorized ({ENV_ALLOW_EXTERNAL_LLM}!=1)")
    if not (allow_real_corpus_transmission and ext_corpus_env):
        reasons.append(f"external corpus transmission unauthorized ({ENV_ALLOW_EXTERNAL_CORPUS}!=1)")
    return fallback, {
        "active_provider_id": fallback.metadata.provider_id,
        "active_model_id": fallback.metadata.model_id,
        "gemini_configured_model": DEFAULT_GEMINI_MODEL_ID,
        "gemini_base_url": DEFAULT_GEMINI_OPENAI_BASE_URL,
        "gemini_api_key_present": has_key,
        "external_transmission_authorized": False,
        "fallback_active": True,
        "gemini_blocked_reason": "; ".join(reasons),
    }
