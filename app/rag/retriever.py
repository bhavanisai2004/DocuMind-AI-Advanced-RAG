"""Unified 5-mode retriever: dense, BM25, dense+rerank, hybrid RRF, and hybrid+rerank."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Sequence

from app.chunking.chunk_contracts import DEFAULT_DOCUMENT_MANIFEST_PATH
from app.chunking.strategy_registry import StrategyRegistryEntry, build_chunking_strategy_registry
from app.embeddings.embedding_contracts import EmbeddingProvider
from app.embeddings.fastembed_provider import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CPU_THREADS,
    DEFAULT_EMBEDDING_CACHE_DB_PATH,
    DEFAULT_FASTEMBED_CACHE_DIR,
    DEFAULT_FASTEMBED_MODEL_ID,
    FastEmbedProvider,
    PURPOSE_QUERY,
)
from app.preprocessing.pipeline_validator import _resolve_inside_workspace, _resolve_workspace_root
from app.rag.bm25_retriever import BM25StoreManager, DEFAULT_BM25_STORAGE_PATH
from app.rag.llm_provider import (
    SCORE_SCALE_BM25,
    SCORE_SCALE_COSINE,
    SCORE_SCALE_CROSS_ENCODER,
    SCORE_SCALE_RRF,
)
from app.rag.reranker import (
    DEFAULT_RERANK_CANDIDATE_K,
    FastEmbedCrossEncoderReranker,
    RerankerProvider,
)
from app.vector_store.qdrant_store import (
    DEFAULT_QDRANT_STORAGE_PATH,
    QdrantVectorStoreManager,
    SearchHit,
)

DEFAULT_STRATEGY_ALIAS = "semantic"
DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20

MODE_DENSE = "dense"
MODE_BM25 = "bm25"
MODE_DENSE_RERANK = "dense_rerank"
MODE_HYBRID = "hybrid"
MODE_HYBRID_RERANK = "hybrid_rerank"
VALID_RETRIEVAL_MODES = (
    MODE_DENSE,
    MODE_BM25,
    MODE_DENSE_RERANK,
    MODE_HYBRID,
    MODE_HYBRID_RERANK,
)
DEFAULT_RETRIEVAL_MODE = MODE_DENSE

# Documented provisional (untuned) candidate & RRF parameters before eval freeze.
DEFAULT_DENSE_CANDIDATE_K = 20
DEFAULT_BM25_CANDIDATE_K = 20
DEFAULT_RRF_K = 60

_STRATEGY_SHORT_ALIASES: dict[str, str] = {
    "fixed": "FIXED_1000_0_V1",
    "overlap": "FIXED_1000_200_V1",
    "fixed_overlap": "FIXED_1000_200_V1",
    "recursive": "RECURSIVE_1000_200_V1",
    "semantic": "SEMANTIC_1000_200_V2",
}


class RetrieverError(RuntimeError):
    """Raised when strategy lookup, mode validation, Top-K validation, or retrieval fails."""


def reciprocal_rank_fusion(
    dense_hits: Sequence[SearchHit],
    bm25_hits: Sequence[SearchHit],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[list[SearchHit], dict[str, dict[str, Any]], float]:
    """Fuse dense and BM25 rankings cleanly using Reciprocal Rank Fusion without mixing score scales."""
    t0 = time.perf_counter()
    if rrf_k < 1:
        raise RetrieverError(f"rrf_k must be >= 1, got {rrf_k!r}.")

    fused_scores: dict[str, float] = {}
    hits_by_id: dict[str, SearchHit] = {}
    provenance: dict[str, dict[str, Any]] = {}
    best_rank_by_id: dict[str, int] = {}

    for hit in dense_hits:
        cid = hit.chunk_id
        hits_by_id[cid] = hit
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rrf_k + hit.rank))
        best_rank_by_id[cid] = min(best_rank_by_id.get(cid, hit.rank), hit.rank)
        prov = provenance.setdefault(cid, {})
        prov["dense_rank"] = int(hit.rank)
        prov["dense_score"] = round(float(hit.score), 6)

    for hit in bm25_hits:
        cid = hit.chunk_id
        if cid not in hits_by_id:
            hits_by_id[cid] = hit
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rrf_k + hit.rank))
        best_rank_by_id[cid] = min(best_rank_by_id.get(cid, hit.rank), hit.rank)
        prov = provenance.setdefault(cid, {})
        prov["bm25_rank"] = int(hit.rank)
        prov["bm25_score"] = round(float(hit.score), 6)

    ordered_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: (-fused_scores[cid], best_rank_by_id[cid], cid),
    )[: int(top_k)]

    fused_hits: list[SearchHit] = []
    for new_rank, cid in enumerate(ordered_ids, start=1):
        base = hits_by_id[cid]
        rrf_val = round(float(fused_scores[cid]), 6)
        provenance[cid]["rrf_score"] = rrf_val
        fused_hits.append(
            SearchHit(
                rank=new_rank,
                score=rrf_val,
                point_id=base.point_id,
                chunk_id=base.chunk_id,
                document_id=base.document_id,
                filename=base.filename,
                title=base.title,
                page_number=base.page_number,
                page_id=base.page_id,
                cleaned_start_offset=base.cleaned_start_offset,
                cleaned_end_offset=base.cleaned_end_offset,
                configuration_id=base.configuration_id,
                chunk_text=base.chunk_text,
                quality_warnings=list(base.quality_warnings),
            )
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return fused_hits, provenance, latency_ms


@dataclass(frozen=True)
class RetrievalResult:
    """Structured output emitted by UnifiedQdrantRetriever across any of the 5 modes."""

    mode: str
    score_scale: str
    strategy_alias: str
    configuration_id: str
    collection_name: str
    query_text: str
    effective_query: str
    document_id_filter: str | None
    top_k: int
    hits: tuple[SearchHit, ...]
    retrieval_latency_ms: float
    dense_latency_ms: float = 0.0
    bm25_latency_ms: float = 0.0
    fusion_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    candidate_provenance: dict[str, dict[str, Any]] = field(default_factory=dict)
    reranker_metadata: dict[str, Any] | None = None
    provisional_params: dict[str, Any] = field(default_factory=dict)


class UnifiedQdrantRetriever:
    """Unified multi-collection retriever supporting dense, BM25, hybrid RRF, and reranking."""

    def __init__(
        self,
        *,
        storage_path: Path = DEFAULT_QDRANT_STORAGE_PATH,
        bm25_storage_path: Path = DEFAULT_BM25_STORAGE_PATH,
        embedding_provider: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        local_files_only: bool = True,
        workspace_root: Path | None = None,
        registry_entries: list[StrategyRegistryEntry] | None = None,
    ) -> None:
        self._workspace_resolved = _resolve_workspace_root(workspace_root)
        self._entries = (
            registry_entries
            if registry_entries is not None
            else build_chunking_strategy_registry(workspace_root=self._workspace_resolved)
        )
        self._by_key: dict[str, StrategyRegistryEntry] = {}
        for entry in self._entries:
            self._by_key[entry.configuration_id.lower()] = entry
            self._by_key[entry.qdrant_collection_name.lower()] = entry
        for alias, cfg_id in _STRATEGY_SHORT_ALIASES.items():
            if cfg_id.lower() in self._by_key:
                self._by_key[alias.lower()] = self._by_key[cfg_id.lower()]

        self._owns_provider = embedding_provider is None
        self._provider: EmbeddingProvider = (
            embedding_provider
            if embedding_provider is not None
            else FastEmbedProvider(
                model_id=DEFAULT_FASTEMBED_MODEL_ID,
                cache_dir=DEFAULT_FASTEMBED_CACHE_DIR,
                cache_db_path=DEFAULT_EMBEDDING_CACHE_DB_PATH,
                threads=DEFAULT_CPU_THREADS,
                batch_size=DEFAULT_BATCH_SIZE,
                local_files_only=local_files_only,
                default_purpose=PURPOSE_QUERY,
                workspace_root=self._workspace_resolved,
            )
        )
        self._store = QdrantVectorStoreManager(storage_path, workspace_root=self._workspace_resolved)
        self._bm25 = BM25StoreManager(
            bm25_storage_path,
            workspace_root=self._workspace_resolved,
            registry_entries=self._entries,
        )
        self._default_reranker: RerankerProvider = (
            reranker
            if reranker is not None
            else FastEmbedCrossEncoderReranker(
                local_files_only=local_files_only,
                workspace_root=self._workspace_resolved,
            )
        )

    def close(self) -> None:
        self._store.close()
        if self._owns_provider and hasattr(self._provider, "close"):
            self._provider.close()

    def __enter__(self) -> UnifiedQdrantRetriever:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def resolve_strategy(self, strategy: str = DEFAULT_STRATEGY_ALIAS) -> StrategyRegistryEntry:
        """Resolve short alias (`semantic`), config ID, or collection name to StrategyRegistryEntry."""
        key = str(strategy).strip().lower()
        if key not in self._by_key:
            raise RetrieverError(
                f"Unknown retrieval strategy {strategy!r}; valid aliases: {sorted(_STRATEGY_SHORT_ALIASES)} "
                f"or collections {[e.qdrant_collection_name for e in self._entries]}."
            )
        return self._by_key[key]

    def list_strategies(self) -> list[dict[str, str]]:
        """List supported retrieval strategies and their backing Qdrant collections."""
        reverse_alias = {v: k for k, v in _STRATEGY_SHORT_ALIASES.items() if k != "fixed_overlap"}
        return [
            {
                "alias": reverse_alias.get(e.configuration_id, e.strategy),
                "configuration_id": e.configuration_id,
                "collection_name": e.qdrant_collection_name,
            }
            for e in self._entries
        ]

    def list_documents(self, manifest_path: Path = DEFAULT_DOCUMENT_MANIFEST_PATH) -> list[dict[str, Any]]:
        """Return document IDs, titles, and filenames available for filtering."""
        resolved = _resolve_inside_workspace(
            manifest_path, self._workspace_resolved, label="Document manifest"
        )
        if not resolved.is_file():
            return []
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        return [
            {
                "document_id": doc["document_id"],
                "title": doc.get("title"),
                "filename": doc.get("filename"),
            }
            for doc in raw.get("documents", [])
        ]

    def retrieve(
        self,
        query_text: str,
        *,
        strategy: str = DEFAULT_STRATEGY_ALIAS,
        mode: str = DEFAULT_RETRIEVAL_MODE,
        top_k: int = DEFAULT_TOP_K,
        document_id: str | None = None,
        effective_query: str | None = None,
        dense_candidate_k: int = DEFAULT_DENSE_CANDIDATE_K,
        bm25_candidate_k: int = DEFAULT_BM25_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
        rerank_candidate_k: int = DEFAULT_RERANK_CANDIDATE_K,
        reranker: RerankerProvider | None = None,
    ) -> RetrievalResult:
        """Execute unified Top-K retrieval in any of the 5 supported retrieval modes."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise RetrieverError("query_text must be a non-empty string.")
        if mode not in VALID_RETRIEVAL_MODES:
            raise RetrieverError(f"Unknown retrieval mode {mode!r}; allowed: {VALID_RETRIEVAL_MODES}.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < MIN_TOP_K or top_k > MAX_TOP_K:
            raise RetrieverError(f"top_k must be an integer between {MIN_TOP_K} and {MAX_TOP_K}, got {top_k!r}.")

        entry = self.resolve_strategy(strategy)
        search_query = (effective_query or query_text).strip()
        uses_dense = mode in (MODE_DENSE, MODE_DENSE_RERANK, MODE_HYBRID, MODE_HYBRID_RERANK)
        uses_bm25 = mode in (MODE_BM25, MODE_HYBRID, MODE_HYBRID_RERANK)
        uses_rerank = mode in (MODE_DENSE_RERANK, MODE_HYBRID_RERANK)

        if uses_dense and not self._store.client.collection_exists(entry.qdrant_collection_name):
            raise RetrieverError(
                f"Qdrant collection '{entry.qdrant_collection_name}' does not exist in storage."
            )

        t_total = time.perf_counter()
        dense_hits: list[SearchHit] = []
        bm25_hits: list[SearchHit] = []
        dense_ms = 0.0
        bm25_ms = 0.0
        fusion_ms = 0.0
        rerank_ms = 0.0
        provenance: dict[str, dict[str, Any]] = {}
        active_reranker_meta: dict[str, Any] | None = None

        dense_fetch_k = (
            max(int(dense_candidate_k), int(rerank_candidate_k) if uses_rerank else top_k, top_k)
            if uses_hybrid_or_rerank(mode)
            else int(top_k)
        )
        bm25_fetch_k = (
            max(int(bm25_candidate_k), int(rerank_candidate_k) if uses_rerank else top_k, top_k)
            if uses_bm25 and mode != MODE_BM25
            else int(top_k)
        )

        if uses_dense:
            d_res = self._store.search(
                entry.qdrant_collection_name,
                query_text=search_query,
                provider=self._provider,
                top_k=dense_fetch_k,
                document_id=document_id,
            )
            dense_hits = list(d_res["hits"])
            dense_ms = float(d_res["latency_ms"])

        if uses_bm25:
            b_res = self._bm25.search(
                entry.configuration_id,
                query_text=search_query,
                top_k=bm25_fetch_k,
                document_id=document_id,
            )
            bm25_hits = list(b_res["hits"])
            bm25_ms = float(b_res["latency_ms"])

        if mode == MODE_DENSE:
            final_hits = dense_hits[:top_k]
            score_scale = SCORE_SCALE_COSINE
            for h in final_hits:
                provenance[h.chunk_id] = {"dense_rank": h.rank, "dense_score": h.score}
        elif mode == MODE_BM25:
            final_hits = bm25_hits[:top_k]
            score_scale = SCORE_SCALE_BM25
            for h in final_hits:
                provenance[h.chunk_id] = {"bm25_rank": h.rank, "bm25_score": h.score}
        elif mode == MODE_DENSE_RERANK:
            candidates = dense_hits[: max(int(rerank_candidate_k), top_k)]
            for h in candidates:
                provenance[h.chunk_id] = {"dense_rank": h.rank, "dense_score": h.score}
            active_reranker = reranker if reranker is not None else self._default_reranker
            active_reranker_meta = active_reranker.metadata.to_dict()
            final_hits, rr_map, rerank_ms = active_reranker.rerank_hits(
                search_query, candidates, top_k=top_k
            )
            for cid, rr_val in rr_map.items():
                provenance.setdefault(cid, {})["rerank_score"] = rr_val
            score_scale = SCORE_SCALE_CROSS_ENCODER
        elif mode == MODE_HYBRID:
            final_hits, provenance, fusion_ms = reciprocal_rank_fusion(
                dense_hits, bm25_hits, rrf_k=int(rrf_k), top_k=top_k
            )
            score_scale = SCORE_SCALE_RRF
        else:  # MODE_HYBRID_RERANK
            fused_pool_k = max(int(rerank_candidate_k), top_k)
            fused_candidates, provenance, fusion_ms = reciprocal_rank_fusion(
                dense_hits, bm25_hits, rrf_k=int(rrf_k), top_k=fused_pool_k
            )
            active_reranker = reranker if reranker is not None else self._default_reranker
            active_reranker_meta = active_reranker.metadata.to_dict()
            final_hits, rr_map, rerank_ms = active_reranker.rerank_hits(
                search_query, fused_candidates, top_k=top_k
            )
            for cid, rr_val in rr_map.items():
                provenance.setdefault(cid, {})["rerank_score"] = rr_val
            score_scale = SCORE_SCALE_CROSS_ENCODER

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        reverse_alias = {v: k for k, v in _STRATEGY_SHORT_ALIASES.items() if k != "fixed_overlap"}

        return RetrievalResult(
            mode=mode,
            score_scale=score_scale,
            strategy_alias=reverse_alias.get(entry.configuration_id, entry.strategy),
            configuration_id=entry.configuration_id,
            collection_name=entry.qdrant_collection_name,
            query_text=query_text.strip(),
            effective_query=search_query,
            document_id_filter=document_id,
            top_k=top_k,
            hits=tuple(final_hits),
            retrieval_latency_ms=total_ms,
            dense_latency_ms=dense_ms,
            bm25_latency_ms=bm25_ms,
            fusion_latency_ms=fusion_ms,
            rerank_latency_ms=rerank_ms,
            candidate_provenance=provenance,
            reranker_metadata=active_reranker_meta,
            provisional_params={
                "dense_candidate_k": int(dense_candidate_k) if uses_dense else None,
                "bm25_candidate_k": int(bm25_candidate_k) if uses_bm25 else None,
                "rrf_k": int(rrf_k) if mode in (MODE_HYBRID, MODE_HYBRID_RERANK) else None,
                "rerank_candidate_k": int(rerank_candidate_k) if uses_rerank else None,
                "tuned_before_eval_freeze": False,
            },
        )


def uses_hybrid_or_rerank(mode: str) -> bool:
    return mode in (MODE_DENSE_RERANK, MODE_HYBRID, MODE_HYBRID_RERANK)
