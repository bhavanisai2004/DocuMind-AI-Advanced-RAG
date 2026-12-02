"""DocuMind AI advanced RAG package with lazy exports (no runpy warnings)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BM25CollectionIndex": ("app.rag.bm25_retriever", "BM25CollectionIndex"),
    "BM25IndexError": ("app.rag.bm25_retriever", "BM25IndexError"),
    "BM25StoreManager": ("app.rag.bm25_retriever", "BM25StoreManager"),
    "BuiltContext": ("app.rag.context_builder", "BuiltContext"),
    "CitationRecord": ("app.rag.pipeline", "CitationRecord"),
    "ConversationSession": ("app.rag.conversation", "ConversationSession"),
    "ConversationTurn": ("app.rag.conversation", "ConversationTurn"),
    "DEFAULT_GEMINI_MODEL_ID": ("app.rag.llm_provider", "DEFAULT_GEMINI_MODEL_ID"),
    "DEFAULT_GEMINI_OPENAI_BASE_URL": ("app.rag.llm_provider", "DEFAULT_GEMINI_OPENAI_BASE_URL"),
    "DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE": ("app.rag.llm_provider", "DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE"),
    "DocuMindRAGPipeline": ("app.rag.pipeline", "DocuMindRAGPipeline"),
    "FastEmbedCrossEncoderReranker": ("app.rag.reranker", "FastEmbedCrossEncoderReranker"),
    "GeminiOpenAIProvider": ("app.rag.llm_provider", "GeminiOpenAIProvider"),
    "LLMAuthorizationError": ("app.rag.llm_provider", "LLMAuthorizationError"),
    "LLMConfigError": ("app.rag.llm_provider", "LLMConfigError"),
    "LLMError": ("app.rag.llm_provider", "LLMError"),
    "LLMGenerationRequest": ("app.rag.llm_provider", "LLMGenerationRequest"),
    "LLMGenerationResponse": ("app.rag.llm_provider", "LLMGenerationResponse"),
    "LLMProvider": ("app.rag.llm_provider", "LLMProvider"),
    "LLMProviderMetadata": ("app.rag.llm_provider", "LLMProviderMetadata"),
    "LatencyBreakdown": ("app.rag.pipeline", "LatencyBreakdown"),
    "LocalExtractiveLLMProvider": ("app.rag.llm_provider", "LocalExtractiveLLMProvider"),
    "MockCrossEncoderReranker": ("app.rag.reranker", "MockCrossEncoderReranker"),
    "MockLLMProvider": ("app.rag.llm_provider", "MockLLMProvider"),
    "OpenAICompatibleLLMProvider": ("app.rag.llm_provider", "OpenAICompatibleLLMProvider"),
    "RAGAnswerResult": ("app.rag.pipeline", "RAGAnswerResult"),
    "RAG_PROMPT_TEMPLATE_VERSION": ("app.rag.prompts", "RAG_PROMPT_TEMPLATE_VERSION"),
    "RerankerError": ("app.rag.reranker", "RerankerError"),
    "RerankerNotReadyError": ("app.rag.reranker", "RerankerNotReadyError"),
    "RetrievalResult": ("app.rag.retriever", "RetrievalResult"),
    "RetrieverError": ("app.rag.retriever", "RetrieverError"),
    "SupportingEvidenceItem": ("app.rag.pipeline", "SupportingEvidenceItem"),
    "UnifiedQdrantRetriever": ("app.rag.retriever", "UnifiedQdrantRetriever"),
    "build_rag_context": ("app.rag.context_builder", "build_rag_context"),
    "build_rag_messages": ("app.rag.prompts", "build_rag_messages"),
    "reciprocal_rank_fusion": ("app.rag.retriever", "reciprocal_rank_fusion"),
    "resolve_gemini_or_fallback": ("app.rag.llm_provider", "resolve_gemini_or_fallback"),
    "validate_grounded_citations": ("app.rag.pipeline", "validate_grounded_citations"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        return getattr(import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
