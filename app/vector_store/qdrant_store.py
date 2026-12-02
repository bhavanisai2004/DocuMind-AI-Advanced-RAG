"""Persistent local Qdrant vector store manager and smoke-search runner for DocuMind AI (Tasks 6 & 7)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import sys
import time
from typing import Any
import uuid

from qdrant_client import QdrantClient, models

from app.chunking.strategy_registry import build_chunking_strategy_registry
from app.embeddings.embedding_contracts import (
    EmbeddingError,
    EmbeddingProvider,
    validate_numeric_vector,
)
from app.embeddings.embedding_pipeline import DEFAULT_APPROVED_EMBEDDINGS_DIR
from app.embeddings.fastembed_provider import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CPU_THREADS,
    DEFAULT_EMBEDDING_CACHE_DB_PATH,
    DEFAULT_EXPECTED_DIMENSION,
    DEFAULT_FASTEMBED_CACHE_DIR,
    DEFAULT_FASTEMBED_MODEL_ID,
    FastEmbedProvider,
    PURPOSE_QUERY,
    get_process_memory_metrics,
)
from app.ingestion.document_validator import PathSecurityError, _is_link_or_reparse_point
from app.preprocessing.pipeline_validator import (
    _configure_utf8_streams,
    _resolve_inside_workspace,
    _resolve_workspace_root,
)

DEFAULT_QDRANT_STORAGE_PATH = Path("data") / "vector_store" / "qdrant"
DOCUMIND_POINT_UUID_NAMESPACE = uuid.UUID("7f3b0c4e-6a8f-4f2d-9b1c-8e4a92d31b05")


class VectorStoreError(RuntimeError):
    """Raised when Qdrant storage validation, indexing, or integrity checks fail."""


def chunk_id_to_point_uuid(chunk_id: str) -> str:
    """Deterministically convert a DocuMind string chunk_id to a Qdrant-compatible UUIDv5."""
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise VectorStoreError(f"chunk_id must be a non-empty string, got {chunk_id!r}.")
    return str(uuid.uuid5(DOCUMIND_POINT_UUID_NAMESPACE, chunk_id))


def _resolve_safe_qdrant_path(storage_path: Path, workspace_root: Path | None) -> Path:
    workspace_resolved = _resolve_workspace_root(workspace_root)
    resolved = _resolve_inside_workspace(
        storage_path, workspace_resolved, label="Qdrant persistent storage"
    )
    if _is_link_or_reparse_point(resolved):
        raise VectorStoreError("Qdrant storage directory cannot be a symlink or reparse point.")
    for forbidden_rel in (Path("data") / "raw", Path("configs"), Path("data") / "processed"):
        fdir = (workspace_resolved / forbidden_rel).resolve(strict=False)
        if resolved.is_relative_to(fdir) or fdir.is_relative_to(resolved):
            raise VectorStoreError(f"Qdrant storage cannot overlap protected '{forbidden_rel}'.")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


@dataclass(frozen=True)
class SearchHit:
    """Single top-K similarity search result with grounded citation metadata."""

    rank: int
    score: float
    point_id: str
    chunk_id: str
    document_id: str
    filename: str | None
    title: str | None
    page_number: int
    page_id: str
    cleaned_start_offset: int
    cleaned_end_offset: int
    configuration_id: str
    chunk_text: str
    quality_warnings: list[str]


class QdrantVectorStoreManager:
    """Manages four isolated persistent local Qdrant collections cleanly on CPU."""

    def __init__(
        self,
        storage_path: Path = DEFAULT_QDRANT_STORAGE_PATH,
        *,
        workspace_root: Path | None = None,
    ) -> None:
        self._workspace_resolved = _resolve_workspace_root(workspace_root)
        self._storage_path = _resolve_safe_qdrant_path(storage_path, self._workspace_resolved)
        self._client: QdrantClient | None = QdrantClient(
            path=str(self._storage_path),
            force_disable_check_same_thread=True,
        )

    @property
    def storage_path(self) -> Path:
        return self._storage_path

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            raise VectorStoreError("QdrantVectorStoreManager client is closed.")
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> QdrantVectorStoreManager:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def ensure_collection(
        self,
        collection_name: str,
        *,
        vector_size: int = DEFAULT_EXPECTED_DIMENSION,
        distance: models.Distance = models.Distance.COSINE,
    ) -> bool:
        """Create collection if absent, or verify existing vector size & distance match."""
        c = self.client
        if c.collection_exists(collection_name):
            info = c.get_collection(collection_name)
            vcfg = info.config.params.vectors
            if not isinstance(vcfg, models.VectorParams) or vcfg.size != vector_size or vcfg.distance != distance:
                raise VectorStoreError(
                    f"Existing collection '{collection_name}' has incompatible config: {vcfg!r}."
                )
            return False
        c.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=distance),
        )
        return True

    def index_collection(
        self,
        collection_name: str,
        *,
        chunks_jsonl_path: Path,
        embeddings_jsonl_path: Path,
        configuration_id: str,
        vector_size: int = DEFAULT_EXPECTED_DIMENSION,
        batch_size: int = 32,
        provider_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pair chunk records with 384-D vectors and upsert deterministically into Qdrant."""
        res_chunks = _resolve_inside_workspace(
            chunks_jsonl_path, self._workspace_resolved, label="Chunks JSONL"
        )
        res_embs = _resolve_inside_workspace(
            embeddings_jsonl_path, self._workspace_resolved, label="Embeddings JSONL"
        )
        if not res_chunks.is_file() or not res_embs.is_file():
            raise VectorStoreError(f"Missing chunk or embedding file for '{collection_name}'.")

        created = self.ensure_collection(collection_name, vector_size=vector_size)

        chunks_by_id: dict[str, dict[str, Any]] = {}
        with res_chunks.open("r", encoding="utf-8") as cfh:
            for ln in cfh:
                s = ln.strip()
                if s:
                    rec = json.loads(s)
                    chunks_by_id[rec["chunk_id"]] = rec

        points_batch: list[models.PointStruct] = []
        upserted = 0
        seen_ids: set[str] = set()
        first_point_ids: list[str] = []

        with res_embs.open("r", encoding="utf-8") as efh:
            for ln in efh:
                s = ln.strip()
                if not s:
                    continue
                erow = json.loads(s)
                cid = erow["chunk_id"]
                if cid in seen_ids:
                    raise VectorStoreError(f"Duplicate embedding row '{cid}' for '{collection_name}'.")
                seen_ids.add(cid)

                crec = chunks_by_id.get(cid)
                if crec is None:
                    raise VectorStoreError(f"Embedding row '{cid}' has no matching chunk record.")
                if crec["configuration_id"] != configuration_id:
                    raise VectorStoreError(
                        f"Mixed configuration '{crec['configuration_id']}' inside '{configuration_id}' input."
                    )
                if erow["chunk_text_sha256"] != crec["chunk_text_sha256"]:
                    raise VectorStoreError(f"Text SHA-256 mismatch on '{cid}'.")

                vec = validate_numeric_vector(
                    erow["vector"], expected_dimension=vector_size, vector_label=cid
                )
                pt_uuid = chunk_id_to_point_uuid(cid)
                if len(first_point_ids) < 3:
                    first_point_ids.append(pt_uuid)

                payload: dict[str, Any] = {
                    "chunk_id": cid,
                    "document_id": crec["document_id"],
                    "page_id": crec["page_id"],
                    "filename": crec["filename"],
                    "title": crec.get("title"),
                    "page_number": int(crec["page_number"]),
                    "total_document_pages": int(crec["total_document_pages"]),
                    "cleaned_start_offset": int(crec["cleaned_start_offset"]),
                    "cleaned_end_offset": int(crec["cleaned_end_offset"]),
                    "original_start_offset": int(crec["original_start_offset"]),
                    "original_end_offset": int(crec["original_end_offset"]),
                    "chunk_text": crec["chunk_text"],
                    "chunk_text_sha256": crec["chunk_text_sha256"],
                    "configuration_id": crec["configuration_id"],
                    "configuration_sha256": crec["configuration_sha256"],
                    "chunking_strategy": crec["chunking_strategy"],
                    "evidence_mapping_status": crec["evidence_mapping_status"],
                    "quality_warnings": list(crec.get("quality_warnings", [])),
                    "has_inherited_quality_warnings": bool(crec.get("has_inherited_quality_warnings", False)),
                }
                if "semantic_execution_fingerprint" in crec:
                    payload["semantic_execution_fingerprint"] = crec["semantic_execution_fingerprint"]
                if provider_metadata:
                    payload["embedding_model_id"] = provider_metadata.get("model_id")
                    payload["embedding_model_revision"] = provider_metadata.get("model_revision")
                    payload["embedding_provider_fingerprint"] = provider_metadata.get("provider_config_sha256")

                points_batch.append(
                    models.PointStruct(id=pt_uuid, vector=list(vec), payload=payload)
                )
                if len(points_batch) >= batch_size:
                    self.client.upsert(collection_name=collection_name, points=points_batch, wait=True)
                    upserted += len(points_batch)
                    points_batch.clear()

        if points_batch:
            self.client.upsert(collection_name=collection_name, points=points_batch, wait=True)
            upserted += len(points_batch)
            points_batch.clear()

        total_cnt = int(self.client.count(collection_name=collection_name, exact=True).count)
        if total_cnt != upserted:
            raise VectorStoreError(
                f"Qdrant collection '{collection_name}' count {total_cnt} != expected {upserted}."
            )
        return {
            "collection_name": collection_name,
            "configuration_id": configuration_id,
            "created_fresh": created,
            "upserted_points": upserted,
            "collection_point_count": total_cnt,
            "sample_point_uuids": first_point_ids,
        }

    def validate_collection_integrity(
        self,
        collection_name: str,
        *,
        expected_count: int,
        expected_configuration_id: str,
        vector_size: int = DEFAULT_EXPECTED_DIMENSION,
    ) -> dict[str, Any]:
        """Verify vector configuration, exact count, and single-strategy isolation."""
        if not self.client.collection_exists(collection_name):
            raise VectorStoreError(f"Qdrant collection missing: {collection_name!r}")
        info = self.client.get_collection(collection_name)
        vcfg = info.config.params.vectors
        if not isinstance(vcfg, models.VectorParams) or vcfg.size != vector_size or vcfg.distance != models.Distance.COSINE:
            raise VectorStoreError(f"Collection '{collection_name}' vector params mismatch: {vcfg!r}")
        cnt = int(self.client.count(collection_name=collection_name, exact=True).count)
        if cnt != expected_count:
            raise VectorStoreError(
                f"Collection '{collection_name}' count mismatch: {cnt} != {expected_count}."
            )
        # Scroll to confirm single-strategy payload isolation across every point
        next_offset = None
        checked = 0
        while True:
            recs, next_offset = self.client.scroll(
                collection_name=collection_name,
                limit=200,
                offset=next_offset,
                with_payload=["configuration_id", "chunk_id", "document_id"],
                with_vectors=False,
            )
            for pt in recs:
                checked += 1
                if (pt.payload or {}).get("configuration_id") != expected_configuration_id:
                    raise VectorStoreError(
                        f"Mixed configuration inside '{collection_name}': {(pt.payload or {}).get('configuration_id')!r}."
                    )
            if next_offset is None:
                break
        if checked != expected_count:
            raise VectorStoreError(
                f"Scroll check covered {checked} points, expected {expected_count} in '{collection_name}'."
            )
        return {
            "collection_name": collection_name,
            "expected_configuration_id": expected_configuration_id,
            "vector_size": vcfg.size,
            "distance": str(vcfg.distance),
            "point_count": cnt,
            "payload_isolation_checked": checked,
            "integrity_ok": True,
        }

    def search(
        self,
        collection_name: str,
        *,
        query_text: str,
        provider: EmbeddingProvider,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Embed a query cleanly and execute cosine top-K similarity search (with optional document filter)."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise EmbeddingError("query_text must be a non-empty string.")
        t0 = time.perf_counter()
        if hasattr(provider, "embed_queries"):
            q_resp = provider.embed_queries(query_text)
        else:
            q_resp = provider.embed_batch([query_text])
        q_vec = validate_numeric_vector(
            q_resp.vectors[0],
            expected_dimension=provider.metadata.embedding_dimension,
            vector_label="query_vector",
        )

        q_filter = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    )
                ]
            )
            if document_id is not None
            else None
        )
        res = self.client.query_points(
            collection_name=collection_name,
            query=list(q_vec),
            query_filter=q_filter,
            limit=int(top_k),
            with_payload=True,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hits: list[SearchHit] = []
        for idx, pt in enumerate(res.points, start=1):
            pl = dict(pt.payload or {})
            hits.append(
                SearchHit(
                    rank=idx,
                    score=round(float(pt.score), 6),
                    point_id=str(pt.id),
                    chunk_id=str(pl.get("chunk_id", "")),
                    document_id=str(pl.get("document_id", "")),
                    filename=pl.get("filename"),
                    title=pl.get("title"),
                    page_number=int(pl.get("page_number", 0)),
                    page_id=str(pl.get("page_id", "")),
                    cleaned_start_offset=int(pl.get("cleaned_start_offset", 0)),
                    cleaned_end_offset=int(pl.get("cleaned_end_offset", 0)),
                    configuration_id=str(pl.get("configuration_id", "")),
                    chunk_text=str(pl.get("chunk_text", "")),
                    quality_warnings=list(pl.get("quality_warnings", [])),
                )
            )
        return {
            "collection_name": collection_name,
            "query_text": query_text,
            "document_id_filter": document_id,
            "top_k": int(top_k),
            "latency_ms": latency_ms,
            "hits": hits,
        }


def index_all_registered_collections(
    *,
    storage_path: Path = DEFAULT_QDRANT_STORAGE_PATH,
    embeddings_dir: Path | None = None,
    chunks_dir: Path | None = None,
    workspace_root: Path | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Index all four strategy collections into persistent local Qdrant and verify persistence on reopen."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    emb_base = (
        workspace_resolved / DEFAULT_APPROVED_EMBEDDINGS_DIR
        if embeddings_dir is None
        else Path(embeddings_dir)
    )
    entries = build_chunking_strategy_registry(
        chunks_dir=chunks_dir, workspace_root=workspace_resolved
    )

    indexing_results: list[dict[str, Any]] = []
    expected_map: dict[str, tuple[str, int]] = {}
    with QdrantVectorStoreManager(storage_path, workspace_root=workspace_resolved) as store:
        for entry in entries:
            c_jsonl = workspace_resolved / entry.chunks_jsonl_path
            e_jsonl = emb_base / entry.output_subdir / "embeddings.jsonl"
            e_man_p = emb_base / entry.output_subdir / "embedding_manifest.json"
            eman = json.loads(e_man_p.read_text(encoding="utf-8"))
            idx_res = store.index_collection(
                entry.qdrant_collection_name,
                chunks_jsonl_path=c_jsonl,
                embeddings_jsonl_path=e_jsonl,
                configuration_id=entry.configuration_id,
                batch_size=batch_size,
                provider_metadata=eman.get("provider_metadata"),
            )
            # Duplicate-safe idempotency check: re-upserting the exact point with full payload preserves count
            pt0 = store.client.retrieve(
                collection_name=entry.qdrant_collection_name,
                ids=[idx_res["sample_point_uuids"][0]],
                with_payload=True,
                with_vectors=True,
            )[0]
            store.client.upsert(
                collection_name=entry.qdrant_collection_name,
                points=[
                    models.PointStruct(
                        id=pt0.id,
                        vector=pt0.vector,
                        payload=pt0.payload,
                    )
                ],
                wait=True,
            )
            after_dup_cnt = int(
                store.client.count(collection_name=entry.qdrant_collection_name, exact=True).count
            )
            if after_dup_cnt != idx_res["collection_point_count"]:
                raise VectorStoreError(
                    f"Duplicate upsert altered count for '{entry.qdrant_collection_name}': "
                    f"{after_dup_cnt} != {idx_res['collection_point_count']}"
                )
            expected_count = int(eman["counts"]["embedded_vector_count"])
            expected_map[entry.qdrant_collection_name] = (entry.configuration_id, expected_count)
            idx_res["duplicate_safe_verified"] = True
            indexing_results.append(idx_res)

    # Reopen Qdrant from disk to verify strict persistence & integrity after restart
    persistence_checks: list[dict[str, Any]] = []
    with QdrantVectorStoreManager(storage_path, workspace_root=workspace_resolved) as reopened:
        for cname, (cfg_id, exp_cnt) in expected_map.items():
            persistence_checks.append(
                reopened.validate_collection_integrity(
                    cname,
                    expected_count=exp_cnt,
                    expected_configuration_id=cfg_id,
                )
            )
    return {
        "storage_path": str(workspace_resolved / storage_path if not Path(storage_path).is_absolute() else storage_path),
        "collections": indexing_results,
        "reopen_persistence_checks": persistence_checks,
        "memory_metrics": get_process_memory_metrics(),
    }


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m app.vector_store.qdrant_store",
        description="Index collections or execute development smoke searches against local Qdrant.",
    )
    parser.add_argument("--index-all", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)

    try:
        output: dict[str, Any] = {}
        if args.index_all:
            output["indexing"] = index_all_registered_collections()
        if args.smoke_test:
            provider = FastEmbedProvider(
                model_id=DEFAULT_FASTEMBED_MODEL_ID,
                cache_dir=DEFAULT_FASTEMBED_CACHE_DIR,
                cache_db_path=DEFAULT_EMBEDDING_CACHE_DB_PATH,
                threads=DEFAULT_CPU_THREADS,
                batch_size=DEFAULT_BATCH_SIZE,
                local_files_only=args.local_files_only,
                default_purpose=PURPOSE_QUERY,
            )
            smoke_queries = [
                ("What is scaled dot-product attention in transformers?", "documind_semantic", None),
                ("How does Reciprocal Rank Fusion combine search rankings?", "documind_recursive", None),
                ("How is Sentence-BERT trained using siamese networks?", "documind_overlap", None),
                ("What metrics does RAGAS evaluate for faithfulness?", "documind_fixed", None),
                ("Why use bi-encoder architectures for dense passage retrieval?", "documind_semantic", "doc_2020_emnlp_main_550_c0ef8f14"),
            ]
            smoke_results = []
            try:
                with QdrantVectorStoreManager() as store:
                    for qtext, cname, doc_filter in smoke_queries:
                        res = store.search(
                            cname,
                            query_text=qtext,
                            provider=provider,
                            top_k=5,
                            document_id=doc_filter,
                        )
                        smoke_results.append(
                            {
                                "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
                                "collection_name": cname,
                                "query_text": qtext,
                                "document_id_filter": doc_filter,
                                "latency_ms": res["latency_ms"],
                                "hits": [
                                    {
                                        "rank": h.rank,
                                        "score": h.score,
                                        "chunk_id": h.chunk_id,
                                        "document_id": h.document_id,
                                        "title": h.title,
                                        "filename": h.filename,
                                        "page_number": h.page_number,
                                        "excerpt": h.chunk_text[:180].replace("\n", " "),
                                    }
                                    for h in res["hits"]
                                ],
                            }
                        )
            finally:
                provider.close()
            output["smoke_queries"] = smoke_results
            output["memory_metrics"] = get_process_memory_metrics()
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0
    except (VectorStoreError, EmbeddingError, PathSecurityError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "DEFAULT_QDRANT_STORAGE_PATH",
    "DOCUMIND_POINT_UUID_NAMESPACE",
    "QdrantVectorStoreManager",
    "SearchHit",
    "VectorStoreError",
    "chunk_id_to_point_uuid",
    "index_all_registered_collections",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
