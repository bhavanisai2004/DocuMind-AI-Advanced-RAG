"""FastAPI backend service owning Qdrant, BM25, Reranker, and RAG orchestration."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import threading
from typing import Any

from fastapi import FastAPI, HTTPException

from app.api.schemas import (
    ChatRequest,
    HealthResponse,
    PlaygroundCompareRequest,
    ReviewStatusUpdateRequest,
    SearchRequest,
)
from app.chunking.chunk_contracts import DEFAULT_DOCUMENT_MANIFEST_PATH
from app.chunking.strategy_registry import build_chunking_strategy_registry
from app.embeddings.fastembed_provider import get_process_memory_metrics
from app.preprocessing.pipeline_validator import _resolve_workspace_root
from app.preprocessing.text_preprocessor import DEFAULT_PREPROCESSING_MANIFEST_PATH
from app.rag.llm_provider import (
    ENV_ALLOW_EXTERNAL_CORPUS,
    ENV_ALLOW_EXTERNAL_LLM,
    GeminiOpenAIProvider,
    LLMAuthorizationError,
    LLMConfigError,
    LLMError,
    LLMExecutionError,
    LocalExtractiveLLMProvider,
    _lookup_runtime_env_var,
    resolve_gemini_or_fallback,
)
from app.rag.conversation import ConversationSession
from app.rag.pipeline import DocuMindRAGPipeline
from app.rag.reranker import FastEmbedCrossEncoderReranker, RerankerError
from app.rag.retriever import RetrieverError, VALID_RETRIEVAL_MODES

DEFAULT_EVAL_DRAFT_PATH = Path("data") / "evaluation" / "evaluation_dataset_draft.json"
DEFAULT_EVAL_FROZEN_PATH = Path("data") / "evaluation" / "evaluation_dataset_frozen.json"
DEFAULT_BENCHMARK_RESULTS_PATH = Path("data") / "evaluation" / "benchmark_results.json"


def _resolve_server_external_flags() -> tuple[bool, bool]:
    """Read current .env/environment authorization gates without exposing any credentials."""
    return (
        _lookup_runtime_env_var(ENV_ALLOW_EXTERNAL_LLM) == "1",
        _lookup_runtime_env_var(ENV_ALLOW_EXTERNAL_CORPUS) == "1",
    )


class BackendState:
    """Thread-safe container holding the single backend-owned pipeline & Qdrant client."""

    def __init__(self, workspace_root: Path | None = None) -> None:
        self.workspace_root = _resolve_workspace_root(workspace_root)
        self.lock = threading.RLock()
        self.pipeline: DocuMindRAGPipeline | None = None

    def startup(self) -> None:
        with self.lock:
            if self.pipeline is None:
                allow_api, allow_corpus = _resolve_server_external_flags()
                self.pipeline = DocuMindRAGPipeline(
                    allow_external_api=allow_api,
                    allow_real_corpus_transmission=allow_corpus,
                )

    def shutdown(self) -> None:
        with self.lock:
            if self.pipeline is not None:
                self.pipeline.close()
                self.pipeline = None

    def get_pipeline(self) -> DocuMindRAGPipeline:
        with self.lock:
            if self.pipeline is None:
                allow_api, allow_corpus = _resolve_server_external_flags()
                self.pipeline = DocuMindRAGPipeline(
                    allow_external_api=allow_api,
                    allow_real_corpus_transmission=allow_corpus,
                )
            return self.pipeline


def _load_documents_catalog(workspace_root: Path) -> list[dict[str, Any]]:
    """Assemble non-fabricated per-document metadata, page counts, and chunk counts."""
    doc_man_p = workspace_root / DEFAULT_DOCUMENT_MANIFEST_PATH
    prep_man_p = workspace_root / DEFAULT_PREPROCESSING_MANIFEST_PATH
    if not doc_man_p.is_file():
        return []

    doc_man = json.loads(doc_man_p.read_text(encoding="utf-8"))
    prep_by_doc: dict[str, dict[str, Any]] = {}
    if prep_man_p.is_file():
        prep_man = json.loads(prep_man_p.read_text(encoding="utf-8"))
        for d in prep_man.get("documents", []):
            prep_by_doc[d["document_id"]] = d

    chunk_counts_by_doc: dict[str, dict[str, int]] = {}
    entries = build_chunking_strategy_registry(workspace_root=workspace_root)
    for entry in entries:
        cman_p = workspace_root / entry.chunking_manifest_path
        if cman_p.is_file():
            cman = json.loads(cman_p.read_text(encoding="utf-8"))
            for d in cman.get("documents", []):
                chunk_counts_by_doc.setdefault(d["document_id"], {})[
                    entry.qdrant_collection_name
                ] = int(d.get("chunk_count", 0))

    catalog: list[dict[str, Any]] = []
    for doc in doc_man.get("documents", []):
        did = doc["document_id"]
        p_info = prep_by_doc.get(did, {})
        catalog.append(
            {
                "document_id": did,
                "title": doc.get("title"),
                "filename": doc.get("filename"),
                "document_type": doc.get("document_type"),
                "publication_identifier": doc.get("publication_identifier"),
                "source_url": doc.get("source_url"),
                "size_bytes": doc.get("size_bytes"),
                "sha256": doc.get("sha256"),
                "page_count": int(p_info.get("processed_page_count", 0)),
                "cleaned_characters": int(
                    p_info.get("cleaned_character_count", p_info.get("cleaned_characters", 0))
                ),
                "cleaned_words": int(
                    p_info.get("cleaned_word_count", p_info.get("cleaned_words", 0))
                ),
                "unresolved_warnings_count": int(
                    p_info.get("pages_with_warnings_count", p_info.get("unresolved_warnings_count", 0))
                ),
                "chunk_counts_by_collection": chunk_counts_by_doc.get(did, {}),
            }
        )
    return catalog


def create_app(*, workspace_root: Path | None = None, custom_state: BackendState | None = None) -> FastAPI:
    """Create the DocuMind AI FastAPI application with single-owner Qdrant lifecycle."""
    state = custom_state if custom_state is not None else BackendState(workspace_root=workspace_root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.startup()
        try:
            yield
        finally:
            state.shutdown()

    app = FastAPI(
        title="DocuMind AI API",
        version="1.0.0",
        description="Local vector/BM25/hybrid RAG backend with cross-encoder reranking and Gemini integration.",
        lifespan=lifespan,
    )
    app.state.documind = state

    @app.get("/health", response_model=HealthResponse)
    def get_health() -> dict[str, Any]:
        with state.lock:
            pipe = state.get_pipeline()
            retriever = pipe.retriever
            entries = retriever._entries
            collections: dict[str, int] = {}
            qdrant_ready = True
            for e in entries:
                cname = e.qdrant_collection_name
                if retriever._store.client.collection_exists(cname):
                    collections[cname] = int(
                        retriever._store.client.count(collection_name=cname, exact=True).count
                    )
                else:
                    qdrant_ready = False
                    collections[cname] = 0

            bm25_ready = all(
                (retriever._bm25.storage_path / e.output_subdir / "bm25_index.json").is_file()
                for e in entries
            )
            rr_probe = FastEmbedCrossEncoderReranker(
                local_files_only=True, workspace_root=state.workspace_root
            )
            docs = _load_documents_catalog(state.workspace_root)
            allow_api, allow_corpus = _resolve_server_external_flags()
            _, live_llm_status = resolve_gemini_or_fallback(
                allow_external_api=allow_api,
                allow_real_corpus_transmission=allow_corpus,
            )
            return {
                "status": "ok" if qdrant_ready else "degraded",
                "service": "documind-api",
                "qdrant_ready": qdrant_ready,
                "bm25_ready": bm25_ready,
                "collections": collections,
                "total_vectors": sum(collections.values()),
                "total_documents": len(docs),
                "total_pages": sum(d.get("page_count", 0) for d in docs),
                "llm_status": live_llm_status,
                "reranker_status": {
                    "model_id": rr_probe.metadata.model_id,
                    "cached_locally": rr_probe.is_model_cached(),
                    "execution_ready": rr_probe.is_model_cached(),
                },
                "memory_metrics": get_process_memory_metrics(),
            }

    @app.get("/documents")
    def get_documents() -> dict[str, Any]:
        docs = _load_documents_catalog(state.workspace_root)
        return {"document_count": len(docs), "documents": docs}

    @app.get("/configurations")
    def get_configurations() -> dict[str, Any]:
        with state.lock:
            pipe = state.get_pipeline()
            entries = pipe.retriever._entries
            strategies = []
            for e in entries:
                cfg = dict(e.configuration)
                cman_p = state.workspace_root / e.chunking_manifest_path
                total_chunks = None
                if cman_p.is_file():
                    cman = json.loads(cman_p.read_text(encoding="utf-8"))
                    total_chunks = int(cman.get("processed_counts", {}).get("chunk_count", 0))
                strategies.append(
                    {
                        "alias": {
                            "FIXED_1000_0_V1": "fixed",
                            "FIXED_1000_200_V1": "overlap",
                            "RECURSIVE_1000_200_V1": "recursive",
                            "SEMANTIC_1000_200_V2": "semantic",
                        }.get(e.configuration_id, e.strategy),
                        "configuration_id": e.configuration_id,
                        "strategy": e.strategy,
                        "qdrant_collection_name": e.qdrant_collection_name,
                        "chunk_count": total_chunks,
                        "maximum_chunk_size": cfg.get("chunk_size", cfg.get("maximum_chunk_size")),
                        "chunk_overlap": cfg.get("chunk_overlap", cfg.get("maximum_overlap")),
                    }
                )
            allow_api, allow_corpus = _resolve_server_external_flags()
            _, live_llm_status = resolve_gemini_or_fallback(
                allow_external_api=allow_api,
                allow_real_corpus_transmission=allow_corpus,
            )
            return {
                "strategies": strategies,
                "retrieval_modes": list(VALID_RETRIEVAL_MODES),
                "score_scales": {
                    "dense": "cosine_similarity (Cosine distance -> [0, 1])",
                    "bm25": "bm25_okapi (Unbounded positive TF-IDF score)",
                    "dense_rerank": "cross_encoder_logit (MS-MARCO raw logit, approx -12..+12)",
                    "hybrid": "rrf_fusion (Reciprocal Rank Fusion 1/(60+rank))",
                    "hybrid_rerank": "cross_encoder_logit (MS-MARCO raw logit over RRF pool)",
                },
                "provisional_defaults": {
                    "top_k": 5,
                    "dense_candidate_k": 20,
                    "bm25_candidate_k": 20,
                    "rrf_k": 60,
                    "rerank_candidate_k": 12,
                },
                "embedding_model": "BAAI/bge-small-en-v1.5 (Qdrant/bge-small-en-v1.5-onnx-Q, 384-D)",
                "reranker_model": "Xenova/ms-marco-MiniLM-L-6-v2",
                "llm_status": live_llm_status,
            }

    @app.post("/search")
    def post_search(req: SearchRequest) -> dict[str, Any]:
        with state.lock:
            pipe = state.get_pipeline()
            try:
                res = pipe.retriever.retrieve(
                    req.query,
                    strategy=req.strategy,
                    mode=req.mode,
                    top_k=req.top_k,
                    document_id=req.document_id,
                    dense_candidate_k=req.dense_candidate_k,
                    bm25_candidate_k=req.bm25_candidate_k,
                    rrf_k=req.rrf_k,
                    rerank_candidate_k=req.rerank_candidate_k,
                )
            except (RetrieverError, RerankerError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        hits_out = []
        for idx, h in enumerate(res.hits, start=1):
            prov = dict(res.candidate_provenance.get(h.chunk_id, {}))
            base_rank = prov.get("dense_rank") or prov.get("bm25_rank")
            rank_delta = (int(base_rank) - idx) if base_rank is not None else None
            hits_out.append(
                {
                    "rank": idx,
                    "score": h.score,
                    "chunk_id": h.chunk_id,
                    "document_id": h.document_id,
                    "title": h.title,
                    "filename": h.filename,
                    "page_number": h.page_number,
                    "cleaned_start_offset": h.cleaned_start_offset,
                    "cleaned_end_offset": h.cleaned_end_offset,
                    "configuration_id": h.configuration_id,
                    "chunk_text": h.chunk_text,
                    "quality_warnings": h.quality_warnings,
                    "score_components": prov,
                    "rank_delta_from_base": rank_delta,
                }
            )
        return {
            "query": res.query_text,
            "strategy_alias": res.strategy_alias,
            "configuration_id": res.configuration_id,
            "collection_name": res.collection_name,
            "mode": res.mode,
            "score_scale": res.score_scale,
            "top_k": res.top_k,
            "document_id_filter": res.document_id_filter,
            "latency": {
                "retrieval_ms": res.retrieval_latency_ms,
                "dense_ms": res.dense_latency_ms,
                "bm25_ms": res.bm25_latency_ms,
                "fusion_ms": res.fusion_latency_ms,
                "rerank_ms": res.rerank_latency_ms,
            },
            "hits": hits_out,
        }

    @app.post("/playground/compare")
    def post_playground_compare(req: PlaygroundCompareRequest) -> dict[str, Any]:
        comparisons: dict[str, Any] = {}
        for mode_name in req.modes:
            sub_req = SearchRequest(
                query=req.query,
                strategy=req.strategy,
                mode=mode_name,
                top_k=req.top_k,
                document_id=req.document_id,
                dense_candidate_k=req.dense_candidate_k,
                bm25_candidate_k=req.bm25_candidate_k,
                rrf_k=req.rrf_k,
                rerank_candidate_k=req.rerank_candidate_k,
            )
            comparisons[mode_name] = post_search(sub_req)
        return {
            "query": req.query,
            "strategy": req.strategy,
            "top_k": req.top_k,
            "results_by_mode": comparisons,
        }

    @app.post("/chat")
    def post_chat(req: ChatRequest) -> dict[str, Any]:
        session = ConversationSession()
        # Rehydrate prior turns concisely for referential follow-up resolution
        pending_q: str | None = None
        for item in req.conversation_history[-8:]:
            if item.role == "user":
                pending_q = item.content
            elif item.role == "assistant" and pending_q is not None:
                session.add_turn(
                    question=pending_q,
                    answer_text=item.content,
                    grounded_status="ANSWERED",
                    strategy=req.strategy,
                )
                pending_q = None

        env_allow_api, env_allow_corpus = _resolve_server_external_flags()
        with state.lock:
            pipe = state.get_pipeline()
            if req.llm_mode == "local":
                explicit_provider = LocalExtractiveLLMProvider()
                turn_llm_status = dict(pipe.llm_resolution_status)
            elif req.llm_mode == "gemini":
                explicit_provider = GeminiOpenAIProvider(
                    allow_external_api=(req.allow_external_llm and env_allow_api),
                    allow_real_corpus_transmission=(req.allow_external_corpus and env_allow_corpus),
                )
                turn_llm_status = dict(pipe.llm_resolution_status)
            else:
                explicit_provider, turn_llm_status = resolve_gemini_or_fallback(
                    allow_external_api=(req.allow_external_llm and env_allow_api),
                    allow_real_corpus_transmission=(req.allow_external_corpus and env_allow_corpus),
                )
            try:
                ans = pipe.ask(
                    req.question,
                    strategy=req.strategy,
                    mode=req.mode,
                    top_k=req.top_k,
                    document_id=req.document_id,
                    dense_candidate_k=req.dense_candidate_k,
                    bm25_candidate_k=req.bm25_candidate_k,
                    rrf_k=req.rrf_k,
                    rerank_candidate_k=req.rerank_candidate_k,
                    conversation=session if session.turns else None,
                    llm_provider=explicit_provider,
                )
            except LLMAuthorizationError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except (RetrieverError, RerankerError, LLMConfigError, LLMExecutionError, LLMError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        payload = ans.to_dict()
        payload["llm_status"] = turn_llm_status
        return payload

    @app.get("/benchmarks")
    def get_benchmarks() -> dict[str, Any]:
        bench_p = state.workspace_root / DEFAULT_BENCHMARK_RESULTS_PATH
        frozen_p = state.workspace_root / DEFAULT_EVAL_FROZEN_PATH
        draft_p = state.workspace_root / DEFAULT_EVAL_DRAFT_PATH

        if bench_p.is_file():
            data = json.loads(bench_p.read_text(encoding="utf-8"))
            return {"status": "COMPLETED", **data}

        draft_summary: dict[str, Any] = {"present": draft_p.is_file(), "frozen": frozen_p.is_file()}
        if draft_p.is_file():
            raw_d = json.loads(draft_p.read_text(encoding="utf-8"))
            items = raw_d.get("questions", [])
            draft_summary["question_count"] = len(items)
            draft_summary["approved_count"] = sum(
                1 for q in items if q.get("manual_verification_status") == "APPROVED"
            )
            draft_summary["verification_status"] = raw_d.get("verification_status")
        return {
            "status": "PENDING_EVALUATION",
            "message": (
                "No real benchmarks executed yet. Review and approve all 50 evaluation questions "
                "and freeze the dataset before tuning or benchmarking."
            ),
            "dataset_status": draft_summary,
            "development_experiments": [],
            "held_out_evaluation": None,
        }

    @app.get("/evaluation/dataset")
    def get_evaluation_dataset() -> dict[str, Any]:
        frozen_p = state.workspace_root / DEFAULT_EVAL_FROZEN_PATH
        if frozen_p.is_file():
            return json.loads(frozen_p.read_text(encoding="utf-8"))
        draft_p = state.workspace_root / DEFAULT_EVAL_DRAFT_PATH
        if draft_p.is_file():
            return json.loads(draft_p.read_text(encoding="utf-8"))
        return {"status": "NOT_CREATED", "questions": []}

    @app.post("/evaluation/review")
    def post_evaluation_review(req: ReviewStatusUpdateRequest) -> dict[str, Any]:
        from app.evaluation.dataset import update_question_review_status

        try:
            updated = update_question_review_status(
                question_id=req.question_id,
                manual_verification_status=req.manual_verification_status,
                reviewer_notes=req.reviewer_notes,
                edited_question=req.edited_question,
                edited_reference_answer=req.edited_reference_answer,
                freeze_if_all_approved=req.freeze_if_all_approved,
                workspace_root=state.workspace_root,
            )
            return updated
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
