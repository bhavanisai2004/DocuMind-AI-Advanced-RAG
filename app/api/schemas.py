"""Pydantic request and response schemas for the DocuMind AI FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

StrategyType = Literal["fixed", "overlap", "recursive", "semantic"]
RetrievalModeType = Literal["dense", "bm25", "dense_rerank", "hybrid", "hybrid_rerank"]
LLMModeType = Literal["auto", "local", "gemini"]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategy: StrategyType = "semantic"
    mode: RetrievalModeType = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = None
    dense_candidate_k: int = Field(default=20, ge=1, le=50)
    bm25_candidate_k: int = Field(default=20, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rerank_candidate_k: int = Field(default=12, ge=1, le=30)


class ChatTurnInput(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    strategy: StrategyType = "semantic"
    mode: RetrievalModeType = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = None
    conversation_history: list[ChatTurnInput] = Field(default_factory=list)
    llm_mode: LLMModeType = "auto"
    allow_external_llm: bool = False
    allow_external_corpus: bool = False
    dense_candidate_k: int = Field(default=20, ge=1, le=50)
    bm25_candidate_k: int = Field(default=20, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rerank_candidate_k: int = Field(default=12, ge=1, le=30)


class PlaygroundCompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategy: StrategyType = "semantic"
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = None
    modes: list[RetrievalModeType] = Field(
        default_factory=lambda: ["dense", "bm25", "dense_rerank", "hybrid", "hybrid_rerank"]
    )
    dense_candidate_k: int = Field(default=20, ge=1, le=50)
    bm25_candidate_k: int = Field(default=20, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rerank_candidate_k: int = Field(default=12, ge=1, le=30)


class ReviewStatusUpdateRequest(BaseModel):
    question_id: str = Field(..., min_length=1)
    manual_verification_status: Literal["APPROVED", "NEEDS_EDIT", "REJECTED", "PENDING_USER_REVIEW"]
    reviewer_notes: str = ""
    edited_question: str | None = None
    edited_reference_answer: str | None = None
    freeze_if_all_approved: bool = False


class HealthResponse(BaseModel):
    status: str
    service: str
    qdrant_ready: bool
    bm25_ready: bool
    collections: dict[str, int]
    total_vectors: int
    total_documents: int
    total_pages: int
    llm_status: dict[str, Any]
    reranker_status: dict[str, Any]
    memory_metrics: dict[str, Any]
