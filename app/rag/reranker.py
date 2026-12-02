"""FastEmbed ONNX cross-encoder reranking interface with fail-closed local model gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Callable, Protocol, Sequence

from app.embeddings.fastembed_provider import DEFAULT_FASTEMBED_CACHE_DIR
from app.ingestion.document_validator import _is_link_or_reparse_point
from app.preprocessing.pipeline_validator import _resolve_inside_workspace, _resolve_workspace_root
from app.vector_store.qdrant_store import SearchHit

DEFAULT_RERANKER_MODEL_ID = "Xenova/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANK_CPU_THREADS = 1
DEFAULT_RERANK_BATCH_SIZE = 8
DEFAULT_RERANK_CANDIDATE_K = 12


class RerankerError(RuntimeError):
    """Base exception for DocuMind cross-encoder reranking failures."""


class RerankerNotReadyError(RerankerError):
    """Raised when the local ONNX reranker weights are missing and auto-download is blocked."""


@dataclass(frozen=True)
class RerankerMetadata:
    """Metadata describing the cross-encoder model without secret leakage."""

    reranker_id: str
    model_id: str
    is_mock: bool
    execution_provider: str
    threads: int
    batch_size: int
    local_files_only: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RerankerProvider(Protocol):
    """Protocol implemented by FastEmbedCrossEncoderReranker and MockCrossEncoderReranker."""

    @property
    def metadata(self) -> RerankerMetadata:
        ...

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        ...

    def rerank_hits(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int,
    ) -> tuple[list[SearchHit], dict[str, float], float]:
        ...


def _find_cached_reranker_dir(cache_dir: Path, model_id: str) -> Path | None:
    """Locate downloaded HuggingFace snapshot directory inside local FastEmbed cache."""
    repo_slug = f"models--{model_id.replace('/', '--')}"
    snapshots_root = cache_dir / repo_slug / "snapshots"
    if not snapshots_root.is_dir():
        return None
    for snap in sorted(snapshots_root.iterdir()):
        onnx_file = snap / "onnx" / "model.onnx"
        tok_file = snap / "tokenizer.json"
        if snap.is_dir() and onnx_file.is_file() and tok_file.is_file():
            return snap
    return None


def _rerank_with_scorer(
    score_fn: Callable[[str, Sequence[str]], list[float]],
    query: str,
    hits: Sequence[SearchHit],
    *,
    top_k: int,
) -> tuple[list[SearchHit], dict[str, float], float]:
    """Deterministically score candidate hits, preserve provenance, and sort descending by logit."""
    if not hits:
        return [], {}, 0.0
    t0 = time.perf_counter()
    docs = [hit.chunk_text for hit in hits]
    scores = score_fn(query, docs)
    if len(scores) != len(hits):
        raise RerankerError(f"Reranker returned {len(scores)} scores for {len(hits)} hits.")

    scored_pairs = sorted(
        zip(hits, scores),
        key=lambda item: (-float(item[1]), item[0].rank, item[0].chunk_id),
    )[: int(top_k)]

    rerank_score_map: dict[str, float] = {
        hit.chunk_id: round(float(sc), 6) for hit, sc in zip(hits, scores)
    }
    reranked_hits: list[SearchHit] = []
    for new_rank, (hit, sc) in enumerate(scored_pairs, start=1):
        reranked_hits.append(
            SearchHit(
                rank=new_rank,
                score=round(float(sc), 6),
                point_id=hit.point_id,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                filename=hit.filename,
                title=hit.title,
                page_number=hit.page_number,
                page_id=hit.page_id,
                cleaned_start_offset=hit.cleaned_start_offset,
                cleaned_end_offset=hit.cleaned_end_offset,
                configuration_id=hit.configuration_id,
                chunk_text=hit.chunk_text,
                quality_warnings=list(hit.quality_warnings),
            )
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return reranked_hits, rerank_score_map, latency_ms


class FastEmbedCrossEncoderReranker:
    """CPU ONNX cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`) with local-only gate."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_RERANKER_MODEL_ID,
        cache_dir: Path = DEFAULT_FASTEMBED_CACHE_DIR,
        threads: int = DEFAULT_RERANK_CPU_THREADS,
        batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
        local_files_only: bool = True,
        workspace_root: Path | None = None,
    ) -> None:
        self._workspace_resolved = _resolve_workspace_root(workspace_root)
        resolved_cache = _resolve_inside_workspace(
            cache_dir, self._workspace_resolved, label="Reranker cache dir"
        )
        if _is_link_or_reparse_point(resolved_cache):
            raise RerankerError("Reranker cache dir cannot be a symlink or reparse point.")
        resolved_cache.mkdir(parents=True, exist_ok=True)
        self._cache_dir = resolved_cache
        self._model_id = model_id
        self._threads = int(threads)
        self._batch_size = int(batch_size)
        self._local_files_only = bool(local_files_only)
        self._encoder: Any | None = None
        self._metadata = RerankerMetadata(
            reranker_id="fastembed_onnx_cross_encoder",
            model_id=model_id,
            is_mock=False,
            execution_provider="CPUExecutionProvider",
            threads=self._threads,
            batch_size=self._batch_size,
            local_files_only=self._local_files_only,
        )

    @property
    def metadata(self) -> RerankerMetadata:
        return self._metadata

    def is_model_cached(self) -> bool:
        return _find_cached_reranker_dir(self._cache_dir, self._model_id) is not None

    def _ensure_loaded(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        cached_snap = _find_cached_reranker_dir(self._cache_dir, self._model_id)
        if self._local_files_only and cached_snap is None:
            raise RerankerNotReadyError(
                f"Cross-encoder model '{self._model_id}' is not present in local cache '{self._cache_dir}'. "
                "Automatic external download is disabled until explicit model-download approval is granted."
            )
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        kwargs: dict[str, Any] = {
            "model_name": self._model_id,
            "cache_dir": str(self._cache_dir),
            "threads": self._threads,
            "providers": ["CPUExecutionProvider"],
            "cuda": False,
        }
        if cached_snap is not None:
            kwargs["specific_model_path"] = str(cached_snap)
            kwargs["local_files_only"] = True
        self._encoder = TextCrossEncoder(**kwargs)
        return self._encoder

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        encoder = self._ensure_loaded()
        return [float(val) for val in encoder.rerank(query, list(documents), batch_size=self._batch_size)]

    def rerank_hits(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int,
    ) -> tuple[list[SearchHit], dict[str, float], float]:
        return _rerank_with_scorer(self.score_pairs, query, hits, top_k=top_k)


class MockCrossEncoderReranker:
    """Deterministic offline mock cross-encoder reranker strictly for synthetic unit tests."""

    def __init__(
        self,
        *,
        score_fn: Callable[[str, str], float] | None = None,
        model_id: str = "mock-ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self._score_fn = score_fn
        self._metadata = RerankerMetadata(
            reranker_id="mock_cross_encoder",
            model_id=model_id,
            is_mock=True,
            execution_provider="CPUExecutionProvider",
            threads=1,
            batch_size=8,
            local_files_only=True,
        )

    @property
    def metadata(self) -> RerankerMetadata:
        return self._metadata

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        if self._score_fn is not None:
            return [float(self._score_fn(query, doc)) for doc in documents]
        q_terms = {w.lower() for w in query.split() if len(w) > 2}
        return [
            float(sum(1 for t in q_terms if t in doc.lower()))
            for doc in documents
        ]

    def rerank_hits(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int,
    ) -> tuple[list[SearchHit], dict[str, float], float]:
        return _rerank_with_scorer(self.score_pairs, query, hits, top_k=top_k)
