"""End-to-end grounded DocuMind RAG pipeline with 5 retrieval modes, Gemini adapter, and strict citations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import time
from typing import Any, Sequence

from app.rag.context_builder import DEFAULT_MAX_CONTEXT_CHARS, build_rag_context
from app.rag.conversation import ConversationSession, expand_query_abbreviations
from app.rag.llm_provider import (
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    LLMGenerationRequest,
    LLMProvider,
    LLM_STATUS_ANSWERED,
    LLM_STATUS_INSUFFICIENT_EVIDENCE,
    find_unfinished_citation_bracket,
    resolve_gemini_or_fallback,
)
from app.rag.prompts import RAG_PROMPT_TEMPLATE_VERSION, build_rag_messages
from app.rag.reranker import DEFAULT_RERANK_CANDIDATE_K, RerankerProvider
from app.rag.retriever import (
    DEFAULT_BM25_CANDIDATE_K,
    DEFAULT_DENSE_CANDIDATE_K,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_RRF_K,
    DEFAULT_STRATEGY_ALIAS,
    DEFAULT_TOP_K,
    UnifiedQdrantRetriever,
)
from app.vector_store.qdrant_store import SearchHit

RAG_STATUS_ANSWERED = LLM_STATUS_ANSWERED
RAG_STATUS_INSUFFICIENT_EVIDENCE = LLM_STATUS_INSUFFICIENT_EVIDENCE
RAG_STATUS_CITATION_VALIDATION_FAILED = "CITATION_VALIDATION_FAILED"


@dataclass(frozen=True)
class CitationRecord:
    """Verified citation linking an answer claim strictly to a retrieved document & physical page."""

    source_number: int
    chunk_id: str
    document_id: str
    title: str
    filename: str
    page_number: int
    score: float
    cleaned_start_offset: int
    cleaned_end_offset: int
    quality_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SupportingEvidenceItem:
    """Retrieved passage displayed alongside provenance and per-stage retrieval scores."""

    source_number: int
    rank: int
    score: float
    chunk_id: str
    document_id: str
    title: str
    filename: str
    page_number: int
    cleaned_start_offset: int
    cleaned_end_offset: int
    configuration_id: str
    is_cited: bool
    quality_warnings: tuple[str, ...]
    excerpt: str
    full_text: str
    score_components: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LatencyBreakdown:
    """Sub-millisecond timings separated across dense, BM25, RRF fusion, rerank, and generation."""

    retrieval_ms: float
    dense_ms: float
    bm25_ms: float
    fusion_ms: float
    rerank_ms: float
    context_build_ms: float
    generation_ms: float
    citation_validation_ms: float
    total_ms: float


@dataclass(frozen=True)
class RAGAnswerResult:
    """Complete grounded QA response including retrieval mode, citations, evidence, and latencies."""

    question: str
    effective_retrieval_query: str
    retrieval_mode: str
    score_scale: str
    strategy_alias: str
    configuration_id: str
    collection_name: str
    top_k: int
    document_id_filter: str | None
    grounded_status: str
    answer_text: str
    insufficiency_or_failure_reason: str | None
    citations: tuple[CitationRecord, ...]
    supporting_evidence: tuple[SupportingEvidenceItem, ...]
    injection_warnings: tuple[dict[str, str], ...]
    validation_errors: tuple[str, ...]
    latency: LatencyBreakdown
    provider_metadata: dict[str, Any] = field(default_factory=dict)
    reranker_metadata: dict[str, Any] | None = None
    finish_reason: str | None = None
    token_usage: dict[str, Any] = field(default_factory=dict)
    prompt_template_version: str = RAG_PROMPT_TEMPLATE_VERSION
    session_id: str | None = None
    turn_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_human(self, *, max_evidence_chars: int = 240) -> str:
        """Render concise, readable QA output with mode, citations, evidence, and latency."""
        lines = [
            f"Question : {self.question}",
            f"Mode     : {self.retrieval_mode} (scale: {self.score_scale})",
            f"Strategy : {self.strategy_alias} ({self.collection_name} | Top-{self.top_k})",
            f"Status   : {self.grounded_status} (provider: {self.provider_metadata.get('provider_id', 'unknown')})",
            "",
            "Answer:",
            f"  {self.answer_text}",
        ]
        if self.insufficiency_or_failure_reason:
            lines.append(f"  Reason: {self.insufficiency_or_failure_reason}")
        if self.validation_errors:
            lines.append(f"  Validation Errors: {list(self.validation_errors)}")

        if self.citations:
            lines.append("")
            lines.append("Citations (Verified Document & Physical Page):")
            for cit in self.citations:
                lines.append(
                    f"  [{cit.source_number}] {cit.title} ({cit.filename}), p.{cit.page_number} "
                    f"| score={cit.score:.4f} | chunk={cit.chunk_id}"
                )

        if self.supporting_evidence:
            lines.append("")
            lines.append("Supporting Retrieved Evidence:")
            for ev in self.supporting_evidence:
                cited_tag = "CITED" if ev.is_cited else "context"
                warn_tag = f" | WARNING={list(ev.quality_warnings)}" if ev.quality_warnings else ""
                snippet = " ".join(ev.full_text.split())
                if len(snippet) > max_evidence_chars:
                    snippet = snippet[:max_evidence_chars].rstrip() + "..."
                lines.append(
                    f"  [{ev.source_number}] [{cited_tag}] {ev.title} ({ev.filename}) p.{ev.page_number} "
                    f"score={ev.score:.4f} {ev.score_components}{warn_tag}"
                )
                lines.append(f"      {snippet}")

        lines.append("")
        lines.append(
            f"Latency  : total={self.latency.total_ms:.2f} ms "
            f"(retrieval={self.latency.retrieval_ms:.2f} ms [dense={self.latency.dense_ms:.2f}, "
            f"bm25={self.latency.bm25_ms:.2f}, rrf={self.latency.fusion_ms:.2f}, "
            f"rerank={self.latency.rerank_ms:.2f}], "
            f"generation={self.latency.generation_ms:.2f} ms)"
        )
        return "\n".join(lines)


_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]]{1,180})\]")
_NUMERIC_GROUP_INNER_RE = re.compile(
    r"^(?:sources?\s*)?\d+(?:\s*(?:,|;|&|\band\b)\s*(?:sources?\s*)?\d+)*$",
    re.IGNORECASE,
)
_CHUNK_HINT_INNER_RE = re.compile(r"(?:doc_|chunk_|__)")
_IGNORED_BRACKETS = frozenset({"CLS", "SEP", "MASK", "PAD", "UNK", "BOS", "EOS", "TODO"})


def validate_grounded_citations(
    *,
    answer_text: str,
    reported_status: str,
    reported_cited_ids: Sequence[str],
    retrieved_hits: Sequence[SearchHit],
) -> tuple[str, str, tuple[CitationRecord, ...], tuple[str, ...]]:
    """Validate numbered [1], grouped [1, 2], and chunk_id citations; normalize display to [1]/[2]."""
    hits_by_id = {hit.chunk_id: (idx, hit) for idx, hit in enumerate(retrieved_hits, start=1)}
    hits_by_num = {idx: hit for idx, hit in enumerate(retrieved_hits, start=1)}
    errors: list[str] = []

    bracket_err = find_unfinished_citation_bracket(answer_text)
    if bracket_err is not None:
        errors.append(bracket_err)

    claimed_source_nums: list[int] = []
    for cid in reported_cited_ids:
        if cid not in hits_by_id:
            errors.append(f"Fabricated or non-retrieved chunk_id citation rejected: [{cid}].")
        else:
            s_num = hits_by_id[cid][0]
            if s_num not in claimed_source_nums:
                claimed_source_nums.append(s_num)

    def _replace_bracket(match: re.Match[str]) -> str:
        raw_inner = match.group(1).strip()
        if not raw_inner or raw_inner.upper() in _IGNORED_BRACKETS:
            return match.group(0)

        if _NUMERIC_GROUP_INNER_RE.fullmatch(raw_inner):
            nums = [int(n) for n in re.findall(r"\d+", raw_inner)]
            resolved_nums: list[int] = []
            for n in nums:
                if n not in hits_by_num:
                    errors.append(
                        f"Out-of-range citation [{n}] (only {len(retrieved_hits)} retrieved sources)."
                    )
                else:
                    if n not in claimed_source_nums:
                        claimed_source_nums.append(n)
                    if n not in resolved_nums:
                        resolved_nums.append(n)
            if resolved_nums:
                return "[" + ", ".join(str(n) for n in resolved_nums) + "]"
            return match.group(0)

        if _CHUNK_HINT_INNER_RE.search(raw_inner):
            parts = [p.strip() for p in re.split(r"\s*[,;]\s*", raw_inner) if p.strip()]
            resolved_nums = []
            for cid in parts:
                if cid not in hits_by_id:
                    errors.append(f"Fabricated or non-retrieved chunk_id citation rejected: [{cid}].")
                else:
                    s_num = hits_by_id[cid][0]
                    if s_num not in claimed_source_nums:
                        claimed_source_nums.append(s_num)
                    if s_num not in resolved_nums:
                        resolved_nums.append(s_num)
            if resolved_nums:
                return "[" + ", ".join(str(n) for n in resolved_nums) + "]"
            return match.group(0)

        return match.group(0)

    normalized_answer = _BRACKET_GROUP_RE.sub(_replace_bracket, answer_text)

    if reported_status == LLM_STATUS_INSUFFICIENT_EVIDENCE and not errors:
        return LLM_STATUS_INSUFFICIENT_EVIDENCE, normalized_answer, (), ()

    if not errors and not claimed_source_nums:
        errors.append("Grounded answer omitted required inline citations ([1] or [chunk_id]).")

    if errors:
        return (
            RAG_STATUS_CITATION_VALIDATION_FAILED,
            DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
            (),
            tuple(dict.fromkeys(errors)),
        )

    verified_citations: list[CitationRecord] = []
    for s_num in claimed_source_nums:
        hit = hits_by_num[s_num]
        verified_citations.append(
            CitationRecord(
                source_number=s_num,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                title=hit.title or "Unknown Title",
                filename=hit.filename or "Unknown File",
                page_number=int(hit.page_number),
                score=float(hit.score),
                cleaned_start_offset=int(hit.cleaned_start_offset),
                cleaned_end_offset=int(hit.cleaned_end_offset),
                quality_warnings=tuple(hit.quality_warnings),
            )
        )
    return RAG_STATUS_ANSWERED, normalized_answer, tuple(verified_citations), ()


def _hit_to_evidence_dict(hit: SearchHit, components: dict[str, Any] | None = None) -> dict[str, Any]:
    data = {
        "rank": hit.rank,
        "score": hit.score,
        "chunk_id": hit.chunk_id,
        "document_id": hit.document_id,
        "title": hit.title,
        "filename": hit.filename,
        "page_number": hit.page_number,
        "chunk_text": hit.chunk_text,
        "quality_warnings": list(hit.quality_warnings),
    }
    if components:
        data.update(components)
    return data


class DocuMindRAGPipeline:
    """Orchestrates unified 5-mode retrieval, prompt building, LLM/fallback, and citations."""

    def __init__(
        self,
        *,
        retriever: UnifiedQdrantRetriever | None = None,
        llm_provider: LLMProvider | None = None,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        contains_real_corpus_data: bool = True,
        allow_external_api: bool = False,
        allow_real_corpus_transmission: bool = False,
    ) -> None:
        self._owns_retriever = retriever is None
        self.retriever = retriever if retriever is not None else UnifiedQdrantRetriever()
        if llm_provider is not None:
            self.llm_provider: LLMProvider = llm_provider
            self.llm_resolution_status: dict[str, Any] = {
                "active_provider_id": llm_provider.metadata.provider_id,
                "active_model_id": llm_provider.metadata.model_id,
                "external_transmission_authorized": False,
                "fallback_active": False,
            }
        else:
            resolved_provider, status = resolve_gemini_or_fallback(
                allow_external_api=allow_external_api,
                allow_real_corpus_transmission=allow_real_corpus_transmission,
            )
            self.llm_provider = resolved_provider
            self.llm_resolution_status = status
        self.max_context_chars = int(max_context_chars)
        self.contains_real_corpus_data = bool(contains_real_corpus_data)

    def close(self) -> None:
        if self._owns_retriever:
            self.retriever.close()

    def __enter__(self) -> DocuMindRAGPipeline:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def ask(
        self,
        question: str,
        *,
        strategy: str = DEFAULT_STRATEGY_ALIAS,
        mode: str = DEFAULT_RETRIEVAL_MODE,
        top_k: int = DEFAULT_TOP_K,
        document_id: str | None = None,
        dense_candidate_k: int = DEFAULT_DENSE_CANDIDATE_K,
        bm25_candidate_k: int = DEFAULT_BM25_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
        rerank_candidate_k: int = DEFAULT_RERANK_CANDIDATE_K,
        reranker: RerankerProvider | None = None,
        conversation: ConversationSession | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> RAGAnswerResult:
        """Execute a complete grounded RAG query under any of the 5 supported retrieval modes."""
        t_start = time.perf_counter()
        active_provider = llm_provider if llm_provider is not None else self.llm_provider

        effective_query = (
            conversation.build_effective_retrieval_query(question)
            if conversation is not None
            else expand_query_abbreviations(question.strip())
        )
        history_msgs = (
            conversation.get_recent_messages() if conversation is not None else ()
        )

        # 1. Unified retrieval (dense, bm25, dense_rerank, hybrid, hybrid_rerank)
        retrieval = self.retriever.retrieve(
            question,
            strategy=strategy,
            mode=mode,
            top_k=top_k,
            document_id=document_id,
            effective_query=effective_query,
            dense_candidate_k=dense_candidate_k,
            bm25_candidate_k=bm25_candidate_k,
            rrf_k=rrf_k,
            rerank_candidate_k=rerank_candidate_k,
            reranker=reranker,
        )

        # 2. Build injection-hardened context under character budget
        t_ctx = time.perf_counter()
        built_ctx = build_rag_context(
            retrieval.hits, max_context_chars=self.max_context_chars
        )
        context_build_ms = round((time.perf_counter() - t_ctx) * 1000.0, 2)

        # 3. Assemble provider-independent RAG prompt payload
        system_prompt, user_prompt, messages = build_rag_messages(
            question=question,
            context_text=built_ctx.context_text,
            conversation_history=history_msgs,
        )
        gen_req = LLMGenerationRequest(
            question=question.strip(),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            messages=messages,
            retrieved_evidence=tuple(
                _hit_to_evidence_dict(h, retrieval.candidate_provenance.get(h.chunk_id))
                for h in built_ctx.included_hits
            ),
            conversation_history=history_msgs,
            effective_query=effective_query,
            score_scale=retrieval.score_scale,
            retrieval_mode=retrieval.mode,
            temperature=active_provider.metadata.temperature,
            max_output_tokens=active_provider.metadata.max_output_tokens,
            contains_real_corpus_data=self.contains_real_corpus_data,
        )

        # 4. Generate answer (protected by fail-closed external transmission gate)
        llm_resp = active_provider.generate(gen_req)

        # 5. Validate citations strictly against current turn's included hits
        t_val = time.perf_counter()
        final_status, final_answer, verified_cits, val_errors = validate_grounded_citations(
            answer_text=llm_resp.answer_text,
            reported_status=llm_resp.grounded_status,
            reported_cited_ids=llm_resp.cited_chunk_ids,
            retrieved_hits=built_ctx.included_hits,
        )
        validation_ms = round((time.perf_counter() - t_val) * 1000.0, 2)

        cited_set = {c.chunk_id for c in verified_cits}
        evidence_items = tuple(
            SupportingEvidenceItem(
                source_number=idx,
                rank=hit.rank,
                score=hit.score,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                title=hit.title or "Unknown Title",
                filename=hit.filename or "Unknown File",
                page_number=int(hit.page_number),
                cleaned_start_offset=int(hit.cleaned_start_offset),
                cleaned_end_offset=int(hit.cleaned_end_offset),
                configuration_id=hit.configuration_id,
                is_cited=(hit.chunk_id in cited_set),
                quality_warnings=tuple(hit.quality_warnings),
                excerpt=" ".join(hit.chunk_text.split())[:240],
                full_text=hit.chunk_text,
                score_components=dict(retrieval.candidate_provenance.get(hit.chunk_id, {})),
            )
            for idx, hit in enumerate(built_ctx.included_hits, start=1)
        )

        reason = llm_resp.insufficiency_reason
        if final_status == RAG_STATUS_CITATION_VALIDATION_FAILED and not reason:
            reason = "; ".join(val_errors)

        turn_idx: int | None = None
        sess_id: str | None = None
        if conversation is not None:
            turn = conversation.add_turn(
                question=question,
                answer_text=final_answer,
                grounded_status=final_status,
                strategy=retrieval.strategy_alias,
                cited_chunk_ids=tuple(c.chunk_id for c in verified_cits),
                document_titles=tuple(dict.fromkeys(c.title for c in verified_cits)),
            )
            turn_idx = turn.turn_index
            sess_id = conversation.session_id

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return RAGAnswerResult(
            question=question.strip(),
            effective_retrieval_query=effective_query,
            retrieval_mode=retrieval.mode,
            score_scale=retrieval.score_scale,
            strategy_alias=retrieval.strategy_alias,
            configuration_id=retrieval.configuration_id,
            collection_name=retrieval.collection_name,
            top_k=retrieval.top_k,
            document_id_filter=document_id,
            grounded_status=final_status,
            answer_text=final_answer,
            insufficiency_or_failure_reason=reason,
            citations=verified_cits,
            supporting_evidence=evidence_items,
            injection_warnings=built_ctx.injection_warnings,
            validation_errors=val_errors,
            latency=LatencyBreakdown(
                retrieval_ms=retrieval.retrieval_latency_ms,
                dense_ms=retrieval.dense_latency_ms,
                bm25_ms=retrieval.bm25_latency_ms,
                fusion_ms=retrieval.fusion_latency_ms,
                rerank_ms=retrieval.rerank_latency_ms,
                context_build_ms=context_build_ms,
                generation_ms=llm_resp.latency_ms,
                citation_validation_ms=validation_ms,
                total_ms=total_ms,
            ),
            provider_metadata=active_provider.metadata.to_dict(),
            reranker_metadata=retrieval.reranker_metadata,
            finish_reason=llm_resp.finish_reason,
            token_usage=dict(llm_resp.raw_response_metadata.get("usage", {})),
            session_id=sess_id,
            turn_index=turn_idx,
        )
